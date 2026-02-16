"""
Port Scanner ML - Full-Featured Interactive Scanner GUI
Multithreaded port scanning with automatic service identification

Built with PySide6 Qt Framework
"""

import sys
import socket
import threading
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import ipaddress

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QTextEdit, QTabWidget,
    QTableWidget, QTableWidgetItem, QMessageBox, QProgressBar,
    QGroupBox, QFormLayout, QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox,
    QHeaderView, QDialog, QDialogButtonBox, QProgressDialog
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QObject
from PySide6.QtGui import QFont, QColor, QIcon

from ml.predict import ServicePredictor
import logging


# Configure logging with console output
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Ensure ML modules also log
for module_name in ['ml.train', 'ml.predict', 'ml.preprocess']:
    module_logger = logging.getLogger(module_name)
    module_logger.setLevel(logging.DEBUG)


class ScanWorker(QThread):
    """Background worker for port scanning to keep UI responsive"""
    progress = Signal(int)  # Port scanned
    found = Signal(dict)    # Port result: {port, status, banner, service, confidence}
    finished = Signal()
    error = Signal(str)
    
    def __init__(self, target: str, ports: List[int], predictor: ServicePredictor, 
                 timeout: float = 2.0, max_workers: int = 50):
        super().__init__()
        self.target = target
        self.ports = ports
        self.predictor = predictor
        self.timeout = timeout
        self.max_workers = max_workers
        self.running = True
    
    def run(self):
        """Execute port scan"""
        try:
            def scan_port(port: int) -> Optional[Dict]:
                """Scan single port and grab banner"""
                if not self.running:
                    return None
                
                sock = None
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(self.timeout)
                    
                    # Try to connect
                    result = sock.connect_ex((self.target, port))
                    
                    if result == 0:  # Port is open
                        banner = ""
                        
                        try:
                            # Receive data that server sends immediately (SSH, FTP, SMTP, etc.)
                            sock.settimeout(self.timeout)
                            data = sock.recv(4096)
                            if data:
                                banner = data.decode('utf-8', errors='ignore').strip()
                                logger.debug(f"Port {port}: Got banner on recv: {repr(banner[:80])}")
                        except socket.timeout:
                            logger.debug(f"Port {port}: Timeout on initial recv")
                        except Exception as e:
                            logger.debug(f"Port {port}: Error on recv: {str(e)}")
                        
                        # If still no banner, try HTTP GET
                        if not banner or len(banner.strip()) < 3:
                            try:
                                sock.send(b"GET / HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                                sock.settimeout(self.timeout)
                                data = sock.recv(4096)
                                if data:
                                    http_response = data.decode('utf-8', errors='ignore').strip()
                                    banner = http_response[:200]
                                    logger.debug(f"Port {port}: Got HTTP response: {repr(banner[:80])}")
                            except Exception as e:
                                logger.debug(f"Port {port}: HTTP request error: {str(e)}")
                        
                        # Classify banner
                        try:
                            if banner and len(banner) > 0:
                                service, confidence = self.predictor.predict_single(banner)
                                logger.info(f"✓ Port {port}: {service} ({confidence:.1f}%)")
                            else:
                                # Fallback: classify by port number if no banner
                                port_based_services = {
                                    22: ('ssh', 100.0),
                                    21: ('ftp', 100.0),
                                    25: ('smtp', 100.0),
                                    80: ('http', 100.0),
                                    443: ('https', 100.0),
                                    3306: ('mysql', 100.0),
                                    5432: ('postgresql', 100.0),
                                }
                                if port in port_based_services:
                                    service, confidence = port_based_services[port]
                                    logger.info(f"✓ Port {port}: {service} ({confidence:.1f}%) [port-based]")
                                else:
                                    service, confidence = "unknown", 0.0
                                    logger.info(f"✓ Port {port}: No banner, unknown service")
                        except Exception as e:
                            logger.error(f"Classification error on port {port}: {str(e)}")
                            service, confidence = "unknown", 0.0
                        
                        result_dict = {
                            'port': port,
                            'status': 'open',
                            'banner': banner[:100] if banner else "(no banner)",
                            'service': service,
                            'confidence': confidence
                        }
                        
                        self.found.emit(result_dict)
                    
                    self.progress.emit(port)
                    
                except Exception as e:
                    logger.error(f"Error scanning port {port}: {str(e)}")
                    self.progress.emit(port)
                
                finally:
                    if sock:
                        try:
                            sock.close()
                        except:
                            pass
                
                return None
            
            # Multithreaded scanning
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {executor.submit(scan_port, port): port for port in self.ports}
                
                for future in as_completed(futures):
                    if not self.running:
                        break
                    try:
                        future.result()
                    except Exception as e:
                        logger.error(f"Scan error: {str(e)}")
            
            self.finished.emit()
        
        except Exception as e:
            self.error.emit(str(e))
            logger.error(f"Fatal scan error: {str(e)}")
    
    def stop(self):
        """Stop scanning"""
        self.running = False


class PortScannerMLApp(QMainWindow):
    """Main GUI for Port Scanner ML with integrated scanning"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔍 Port Scanner ML - Network Service Classifier")
        self.setGeometry(50, 50, 1400, 900)
        
        # State
        self.predictor: Optional[ServicePredictor] = None
        self.model_loaded = False
        self.scan_worker: Optional[ScanWorker] = None
        self.scan_results: List[Dict] = []
        self.is_scanning = False
        
        # Setup UI
        self.setup_ui()
        self.load_model()
        self.set_styles()
    
    def setup_ui(self):
        """Setup main interface"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        
        # Header
        header_layout = QHBoxLayout()
        title = QLabel("🔍 Network Port Scanner + ML Service Classifier")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        
        self.status_label = QLabel("🔴 Loading Model...")
        status_font = QFont()
        status_font.setPointSize(11)
        self.status_label.setFont(status_font)
        
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)
        main_layout.addLayout(header_layout)
        
        # Tabs
        tabs = QTabWidget()
        
        # Tab 1: Scanner
        scanner_tab = self.create_scanner_tab()
        tabs.addTab(scanner_tab, "🔍 Scanner")
        
        # Tab 2: Results
        results_tab = self.create_results_tab()
        tabs.addTab(results_tab, "📊 Results")
        
        main_layout.addWidget(tabs)
        central_widget.setLayout(main_layout)
    
    def create_scanner_tab(self) -> QWidget:
        """Create scanner tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Input section
        input_group = QGroupBox("📌 Scan Target Configuration")
        input_layout = QFormLayout()
        
        # Target input
        self.target_input = QLineEdit()
        self.target_input.setPlaceholderText("e.g., 192.168.1.1 or example.com")
        input_layout.addRow("Target Host:", self.target_input)
        
        # Port range section
        port_range_layout = QHBoxLayout()
        
        # Start port
        self.port_start = QSpinBox()
        self.port_start.setMinimum(1)
        self.port_start.setMaximum(65535)
        self.port_start.setValue(1)
        port_range_layout.addWidget(QLabel("Start:"))
        port_range_layout.addWidget(self.port_start)
        
        # End port
        self.port_end = QSpinBox()
        self.port_end.setMinimum(1)
        self.port_end.setMaximum(65535)
        self.port_end.setValue(1000)
        port_range_layout.addWidget(QLabel("End:"))
        port_range_layout.addWidget(self.port_end)
        
        # Preset ranges
        self.port_preset = QComboBox()
        self.port_preset.addItems([
            "Custom",
            "Common (1-1024)",
            "Top 100 (1-100)",
            "Web (80, 443, 8080)",
            "SSH/FTP (21-22)",
            "Database (3306, 5432)",
            "All (1-65535)"
        ])
        self.port_preset.currentTextChanged.connect(self.on_preset_changed)
        port_range_layout.addWidget(self.port_preset)
        
        input_layout.addRow("Port Range:", port_range_layout)
        
        # Timeout
        timeout_layout = QHBoxLayout()
        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setMinimum(0.1)
        self.timeout_spin.setMaximum(10.0)
        self.timeout_spin.setSingleStep(0.1)
        self.timeout_spin.setValue(0.5)
        timeout_layout.addWidget(self.timeout_spin)
        timeout_layout.addWidget(QLabel("seconds"))
        timeout_layout.addStretch()
        input_layout.addRow("Connection Timeout:", timeout_layout)
        
        # Threads
        threads_layout = QHBoxLayout()
        self.threads_spin = QSpinBox()
        self.threads_spin.setMinimum(1)
        self.threads_spin.setMaximum(200)
        self.threads_spin.setValue(50)
        threads_layout.addWidget(self.threads_spin)
        threads_layout.addWidget(QLabel("concurrent threads"))
        threads_layout.addStretch()
        input_layout.addRow("Thread Pool:", threads_layout)
        
        input_group.setLayout(input_layout)
        layout.addWidget(input_group)
        
        # Scan button
        self.scan_button = QPushButton("▶️  START SCAN")
        self.scan_button.setMaximumHeight(50)
        scan_font = QFont()
        scan_font.setPointSize(14)
        scan_font.setBold(True)
        self.scan_button.setFont(scan_font)
        self.scan_button.clicked.connect(self.start_scan)
        self.scan_button.setStyleSheet("background-color: #2E7D32; color: white;")
        layout.addWidget(self.scan_button)
        
        # Progress
        progress_group = QGroupBox("⏳ Scan Progress")
        progress_layout = QVBoxLayout()
        
        self.progress_label = QLabel("Ready to scan...")
        progress_layout.addWidget(self.progress_label)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(100)
        progress_layout.addWidget(self.progress_bar)
        
        self.port_count_label = QLabel("Ports scanned: 0/0")
        progress_layout.addWidget(self.port_count_label)
        
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        
        # Live results (preview)
        live_group = QGroupBox("📡 Live Results (as ports are found)")
        live_layout = QVBoxLayout()
        
        self.live_results = QTextEdit()
        self.live_results.setReadOnly(True)
        self.live_results.setMaximumHeight(200)
        self.live_results.setFont(QFont("Courier", 9))
        live_layout.addWidget(self.live_results)
        
        live_group.setLayout(live_layout)
        layout.addWidget(live_group)
        
        layout.addStretch()
        return widget
    
    def create_results_tab(self) -> QWidget:
        """Create results tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Summary
        summary_layout = QHBoxLayout()
        
        self.summary_label = QLabel("No scan yet")
        summary_font = QFont()
        summary_font.setPointSize(12)
        summary_font.setBold(True)
        self.summary_label.setFont(summary_font)
        summary_layout.addWidget(self.summary_label)
        summary_layout.addStretch()
        
        export_btn = QPushButton("💾 Export Results")
        export_btn.clicked.connect(self.export_results)
        summary_layout.addWidget(export_btn)
        
        clear_btn = QPushButton("🗑️  Clear Results")
        clear_btn.clicked.connect(self.clear_results)
        summary_layout.addWidget(clear_btn)
        
        layout.addLayout(summary_layout)
        
        # Results table
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(6)
        self.results_table.setHorizontalHeaderLabels([
            "Port", "Status", "Banner", "Service", "Confidence", "Time"
        ])
        
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        
        layout.addWidget(self.results_table)
        
        return widget
    
    
    def load_model(self):
        """Load the ML model"""
        try:
            # Use absolute path relative to script location, not working directory
            script_dir = Path(__file__).parent.absolute()
            model_dir = script_dir / "models"
            
            if not model_dir.exists():
                self.update_status("🔴 Models not found - Train first!", error=True)
                logger.error(f"Models directory not found at: {model_dir}")
                return
            
            self.predictor = ServicePredictor(
                model_path=str(model_dir / "xgb_model.pkl"),
                vectorizer_path=str(model_dir / "tfidf_vectorizer.pkl"),
                encoder_path=str(model_dir / "label_encoder.pkl")
            )
            self.model_loaded = True
            
            services = len(self.predictor.get_service_classes())
            self.update_status(f"✅ Model Ready ({services} services)")
            logger.info(f"✅ Model loaded: {services} service classes from {model_dir}")
            
        except Exception as e:
            self.update_status(f"🔴 Error loading model: {str(e)}", error=True)
            logger.error(f"Failed to load model: {str(e)}")
    
    def on_preset_changed(self, text: str):
        """Handle port range preset changes"""
        presets = {
            "Common (1-1024)": (1, 1024),
            "Top 100 (1-100)": (1, 100),
            "Web (80, 443, 8080)": (80, 80),
            "SSH/FTP (21-22)": (21, 22),
            "Database (3306, 5432)": (3306, 5432),
            "All (1-65535)": (1, 65535),
        }
        
        if text in presets:
            start, end = presets[text]
            self.port_start.setValue(start)
            self.port_end.setValue(end)
    
    def start_scan(self):
        """Start port scan"""
        if not self.model_loaded:
            QMessageBox.warning(self, "Model Not Loaded", "Please train the model first!")
            return
        
        target = self.target_input.text().strip()
        if not target:
            QMessageBox.warning(self, "No Target", "Please enter a target host!")
            return
        
        # Validate target
        try:
            socket.gethostbyname(target)
        except socket.gaierror:
            QMessageBox.critical(self, "Invalid Target", f"Cannot resolve: {target}")
            return
        
        # Get port range
        port_start = self.port_start.value()
        port_end = self.port_end.value()
        
        if port_start > port_end:
            QMessageBox.warning(self, "Invalid Range", "Start port must be <= end port!")
            return
        
        ports = list(range(port_start, port_end + 1))
        
        if len(ports) > 10000:
            reply = QMessageBox.question(
                self, "Large Scan",
                f"Scanning {len(ports)} ports may take a while. Continue?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return
        
        # Clear previous results
        self.scan_results = []
        self.results_table.setRowCount(0)
        self.live_results.clear()
        
        # Setup progress
        self.progress_bar.setMaximum(len(ports))
        self.progress_bar.setValue(0)
        self.is_scanning = True
        self.scan_button.setEnabled(False)
        self.scan_button.setText("⏹️  SCANNING...")
        
        # Start scan worker
        self.scan_worker = ScanWorker(
            target=target,
            ports=ports,
            predictor=self.predictor,
            timeout=self.timeout_spin.value(),
            max_workers=self.threads_spin.value()
        )
        
        self.scan_worker.progress.connect(self.on_port_scanned)
        self.scan_worker.found.connect(self.on_port_found)
        self.scan_worker.finished.connect(self.on_scan_finished)
        self.scan_worker.error.connect(self.on_scan_error)
        
        self.scan_worker.start()
        self.progress_label.setText(f"Scanning {len(ports)} ports ({port_start}-{port_end})...")
    
    def on_port_scanned(self, port: int):
        """Update progress as each port is scanned"""
        current = self.progress_bar.value() + 1
        self.progress_bar.setValue(current)
        self.port_count_label.setText(f"Ports scanned: {current}/{self.progress_bar.maximum()}")
    
    def on_port_found(self, result: Dict):
        """Add found port to results"""
        self.scan_results.append(result)
        
        # Add to table
        row = self.results_table.rowCount()
        self.results_table.insertRow(row)
        
        # Port
        port_item = QTableWidgetItem(str(result['port']))
        port_item.setFont(QFont("Courier", 10))
        port_item.setFont(QFont("Courier", 10))
        self.results_table.setItem(row, 0, port_item)
        
        # Status
        status_item = QTableWidgetItem(result['status'].upper())
        status_item.setForeground(QColor("#2E7D32"))
        status_item.setFont(QFont("Courier", 9))
        self.results_table.setItem(row, 1, status_item)
        
        # Banner
        banner = result['banner'][:60]
        banner_item = QTableWidgetItem(banner)
        banner_item.setFont(QFont("Courier", 8))
        self.results_table.setItem(row, 2, banner_item)
        
        # Service
        service_item = QTableWidgetItem(result['service'].upper())
        service_item.setFont(QFont("Courier", 9))
        service_item.setForeground(QColor("#1976D2"))
        self.results_table.setItem(row, 3, service_item)
        
        # Confidence
        conf = result['confidence']
        conf_item = QTableWidgetItem(f"{conf:.1f}%")
        if conf >= 80:
            conf_item.setForeground(QColor("#2E7D32"))
        elif conf >= 60:
            conf_item.setForeground(QColor("#F57C00"))
        else:
            conf_item.setForeground(QColor("#D32F2F"))
        self.results_table.setItem(row, 4, conf_item)
        
        # Time
        time_item = QTableWidgetItem(datetime.now().strftime("%H:%M:%S"))
        self.results_table.setItem(row, 5, time_item)
        
        # Update live results
        live_text = self.live_results.toPlainText()
        live_text += f"✓ Port {result['port']:5d} {result['status']:6s} {result['service']:12s} {conf:5.1f}%\n"
        self.live_results.setText(live_text)
        
        # Auto-scroll
        self.live_results.verticalScrollBar().setValue(
            self.live_results.verticalScrollBar().maximum()
        )
    
    def on_scan_finished(self):
        """Scan completed"""
        self.is_scanning = False
        self.scan_button.setEnabled(True)
        self.scan_button.setText("▶️  START SCAN")
        
        # Update summary
        open_ports = len(self.scan_results)
        if open_ports > 0:
            avg_conf = sum(r['confidence'] for r in self.scan_results) / open_ports
            self.summary_label.setText(
                f"✅ Scan Complete: {open_ports} open port(s), "
                f"avg confidence: {avg_conf:.1f}%"
            )
        else:
            self.summary_label.setText("✅ Scan Complete: No open ports found")
        
        self.progress_label.setText("Scan finished!")
        QMessageBox.information(
            self, "Scan Complete",
            f"Found {open_ports} open port(s)"
        )
        logger.info(f"✅ Scan completed: {open_ports} ports found")
    
    def on_scan_error(self, error: str):
        """Handle scan error"""
        self.is_scanning = False
        self.scan_button.setEnabled(True)
        self.scan_button.setText("▶️  START SCAN")
        QMessageBox.critical(self, "Scan Error", f"Error: {error}")
        logger.error(f"❌ Scan error: {error}")
    
    def export_results(self):
        """Export results to CSV"""
        if not self.scan_results:
            QMessageBox.warning(self, "No Results", "Run a scan first!")
            return
        
        import csv
        filename = f"scan_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        try:
            with open(filename, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['port', 'status', 'banner', 'service', 'confidence'])
                writer.writeheader()
                writer.writerows(self.scan_results)
            
            QMessageBox.information(self, "Export Complete", f"Saved to: {filename}")
            logger.info(f"✅ Results exported to {filename}")
        
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Error: {str(e)}")
    
    def clear_results(self):
        """Clear all results"""
        self.scan_results = []
        self.results_table.setRowCount(0)
        self.live_results.clear()
        self.summary_label.setText("No scan yet")
        logger.info("✅ Results cleared")
    
    def update_status(self, message: str, error: bool = False):
        """Update status label"""
        color = "#D32F2F" if error else "#2E7D32"
        self.status_label.setText(message)
        self.status_label.setStyleSheet(f"color: {color};")
    
    def set_styles(self):
        """Set application styles"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #F5F5F5;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #CCCCCC;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #1976D2;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1565C0;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
            }
            QPushButton:disabled {
                background-color: #CCCCCC;
            }
            QLineEdit, QTextEdit, QSpinBox, QComboBox {
                border: 2px solid #CCCCCC;
                border-radius: 5px;
                padding: 5px;
                background-color: white;
            }
            QLineEdit:focus, QTextEdit:focus {
                border: 2px solid #1976D2;
            }
            QLabel {
                color: #333333;
            }
            QTableWidget {
                border: 2px solid #CCCCCC;
                border-radius: 5px;
                gridline-color: #EEEEEE;
                background-color: white;
            }
            QHeaderView::section {
                background-color: #1976D2;
                color: white;
                padding: 5px;
                border: none;
                font-weight: bold;
            }
            QTabWidget::pane {
                border: 2px solid #CCCCCC;
                border-radius: 5px;
            }
            QTabBar::tab {
                background-color: #E0E0E0;
                color: #333333;
                padding: 8px 20px;
                margin-right: 2px;
                border-radius: 5px 5px 0px 0px;
            }
            QTabBar::tab:selected {
                background-color: #1976D2;
                color: white;
                font-weight: bold;
            }
            QProgressBar {
                border: 2px solid #CCCCCC;
                border-radius: 5px;
                text-align: center;
                height: 25px;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
            }
        """)
    
    def closeEvent(self, event):
        """Handle window close"""
        if self.is_scanning and self.scan_worker:
            self.scan_worker.stop()
            self.scan_worker.wait()
        event.accept()


def main():
    """Launch the application"""
    app = QApplication(sys.argv)
    window = PortScannerMLApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
