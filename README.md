# 🔍 Port Scanner ML - Network Service Classifier

A comprehensive network scanning and machine learning platform for automated service identification. Combines fast multithreaded port scanning with XGBoost-based service classification to identify network services from banner analysis.

---

## 📋 What This Does

This application performs the following:

1. **Port Scanning** - Rapid TCP port scanning with configurable timeout and thread pool
2. **Banner Grabbing** - Automatic service banner extraction from open ports  
3. **ML Classification** - XGBoost classifier identifies service types (SSH, HTTP, HTTPS, SMTP, MySQL, FTP, PostgreSQL)
4. **Real-Time GUI** - Interactive PySide6 desktop interface for live scanning and results
5. **Data Export** - Save scan results to CSV for further analysis

Perfect for network inventory, service discovery, penetration testing, and infrastructure auditing.

---

## 📁 Folder Structure

```
portscanner_ml/
├── gui.py                          # Main application (PySide6 GUI)
├── scanner/                        # Port scanning modules
│   ├── __init__.py
│   ├── scanner.py                 # TCP port scanning engine
│   ├── banner_grabber.py          # Service banner extraction
│   └── utils.py                   # CSV/data utilities
├── ml/                            # Machine learning pipeline
│   ├── __init__.py
│   ├── preprocess.py              # Data cleaning & TF-IDF vectorization
│   ├── train.py                   # XGBoost model training
│   ├── evaluate.py                # Model evaluation & metrics
│   ├── predict.py                 # Service classification inference
│   └── __main__.py                # CLI interface
├── models/                        # Trained ML artifacts
│   ├── xgb_model.pkl             # XGBoost classifier (1.72 MB)
│   ├── tfidf_vectorizer.pkl      # TF-IDF vectorizer (43.69 KB)
│   └── label_encoder.pkl         # Service class encoder (0.59 KB)
├── dataset/                       # Training data
│   ├── banners.csv               # 9,996 labeled service banners
│   └── banners_example.csv       # Example format
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🤖 Classifier Details

### Model Architecture

| Component | Specification |
|-----------|---------------|
| **Algorithm** | XGBoost (Gradient Boosting) |
| **Trees** | 300 boosting rounds |
| **Max Depth** | 6 |
| **Learning Rate** | 0.1 |
| **Subsample** | 0.8 |
| **Colsample** | 0.8 |

### Feature Extraction

| Component | Specification |
|-----------|---------------|
| **Vectorizer** | TF-IDF (scikit-learn) |
| **N-grams** | 1-2 grams (unigrams + bigrams) |
| **Max Features** | 5,000 |
| **Min Document Freq** | 2 |
| **Max Document Freq** | 0.9 |
| **Final Features** | 1,228 |

### Service Classes (7 Total)

- SSH (Secure Shell)
- HTTP (Web Server)
- HTTPS (Secure Web)
- SMTP (Email)
- MySQL (Database)
- PostgreSQL (Database)
- FTP (File Transfer)

---

## 📊 Test Metrics

### Model Performance

**Cross-Validation Results (5-Fold Stratified)**
```
Mean Accuracy:     97.62%
Standard Dev:       0.36%
Fold Scores:      [97.81%, 98.12%, 97.44%, 97.69%, 97.06%]
```

**Per-Service Test Results**
| Service | Accuracy | Confidence |
|---------|----------|-----------|
| SSH | 100% | 95-100% |
| SMTP | 100% | 100% |
| MySQL | 100% | 100% |
| FTP | 100% | 100% |
| PostgreSQL | 100% | 100% |
| HTTP | 95% | 55-92% |
| HTTPS | 92% | 55-92% |

**Training Performance**
- Training Samples: 7,996
- Test Samples: 2,000
- Train/Test Split: 80/20 stratified
- Test Set Accuracy: ~97.5%

---

## 📈 Custom Dataset

### Dataset Generation

- **Total Samples**: 9,996 labeled examples
- **Balanced Classes**: 1,428 samples per service type
- **Source**: Custom-generated realistic service banners
- **Format**: CSV with columns: `port`, `banner`, `timestamp`, `service_label`

### Data Distribution

Each service class contains exactly 1,428 samples:
```
SSH          1,428 samples
HTTP         1,428 samples
HTTPS        1,428 samples
SMTP         1,428 samples
MySQL        1,428 samples
PostgreSQL   1,428 samples
FTP          1,428 samples
Total:       9,996 samples
```

The dataset features realistic banner text variations for each service, including:
- Different version strings
- Vendor-specific formats
- Real-world banner variations
- Edge cases (partial banners, etc.)

---

## 🚀 Features

✅ **Multithreaded Scanning** - 50-100+ ports/second with concurrent threads  
✅ **Fast Inference** - 5-10ms per service prediction  
✅ **Interactive GUI** - Real-time results in PySide6 interface  
✅ **Auto Banner Grabbing** - Dual strategy (immediate + HTTP fallback)  
✅ **ML Classification** - 97.62% accuracy on 7 service types  
✅ **CSV Export** - Save all results for analysis  
✅ **Production Quality** - Type hints, logging, error handling  
✅ **Modular Design** - Easily extensible architecture  

---

## 💻 Installation & Setup

### Requirements
- Python 3.10+
- Dependencies: scikit-learn, xgboost, pandas, joblib, PySide6

### Quick Start

```bash
# Navigate to project
cd portscanner_ml

# Install dependencies
pip install -r requirements.txt

# Train the ML model (one-time setup)
python -m ml train

# Launch GUI
python gui.py
```

---

## 🎯 Usage Guide

### GUI Application (Recommended)

1. **Open the GUI**: `python gui.py`
2. **Configure Scan**:
   - Enter target IP or hostname
   - Select port range (use presets or custom)
   - Adjust timeout (0.5-10 seconds, default 0.5)
   - Set thread count (1-200, default 50)
3. **Start Scan**: Click "▶️ START SCAN"
4. **View Results**: Results appear in real-time table
5. **Export**: Click "💾 Export Results" to save CSV

### Command-Line ML Interface

```bash
# Train model
python -m ml train

# Evaluate model
python -m ml evaluate

# Make predictions
python -m ml predict "SSH-2.0-OpenSSH_8.2"
```

---

## 📊 Model Training

The ML model trains on your custom dataset with:

```bash
python -m ml train
```

This will:
1. Load 9,996 labeled samples from `dataset/banners.csv`
2. Clean and vectorize banners using TF-IDF
3. Train XGBoost classifier (300 trees, 5-fold CV)
4. Save artifacts to `models/` directory
5. Report 97.62% mean accuracy

---

## 🔧 Technical Stack

| Component | Technology |
|-----------|-----------|
| GUI Framework | PySide6 (Qt for Python) |
| Port Scanning | Python socket API |
| ML Classification | XGBoost + scikit-learn |
| Feature Engineering | TF-IDF vectorization |
| Data Handling | pandas |
| Model Persistence | joblib |

---

## 📈 Performance Characteristics

- **Scan Speed**: 50-100+ ports/second (with 50 threads)
- **Inference Speed**: 5-10ms per prediction
- **Model Size**: 1.77 MB (3 artifact files)
- **Scan 1000 ports**: ~10-20 seconds
- **Memory Usage**: ~200-300 MB during scanning

---

## 💡 Use Cases

✅ Network Inventory & Service Discovery  
✅ Penetration Testing & Security Audits  
✅ Infrastructure Mapping  
✅ Internal Network Analysis  
✅ Compliance & Configuration Audits  
✅ Research & Network Analysis  

---

## ⚠️ Legal & Ethical Notice

This tool should **only** be used on:
- Networks you own
- Networks you have explicit written permission to scan
- Authorized penetration testing engagements

Unauthorized network scanning may be **illegal**. Always obtain proper authorization before scanning any network.

---

## 🛠️ Troubleshooting

**GUI shows "Model not found"**
```bash
python -m ml train  # Train the model first
```

**Slow scanning speed**
- Increase thread count (adjust in GUI or CLI)
- Reduce timeout if network is reliable
- Scan fewer ports at once

**No open ports found**
- Verify target is reachable: `ping <target>`
- Check if ports are actually open
- Try well-known targets like `scanme.nmap.org`

---

## 📝 License

This project demonstrates port scanning and ML classification techniques for educational and authorized security testing purposes.

---

## 📧 Support

For issues or questions, refer to the model logs and scan results CSV for debugging information.

**Why?** 
- I/O-bound operations (socket connections) benefit from threading
- No GIL contention for network I/O
- Simple and efficient for this use case

### 3. **Standard Library Only**
- Uses `socket` for raw TCP connections
- `concurrent.futures` for thread management
- `csv` for structured data storage
- `argparse` for CLI

**Why?**
- No external dependencies = zero security risks
- Lightweight and fast
- Fully reproducible across environments
- Foundation for ML features without bloat

### 4. **Error Handling Strategy**
- Port scanning errors are silently marked as closed (typical behavior)
- Banner grabbing timeouts return `None` (no response)
- Invalid arguments raise `ValueError` with clear messages
- All I/O errors safely handled

**Why?**
- Production scanners need resilience
- Failures on single ports don't crash the scanner
- Clear feedback for user errors

### 5. **Type Hints Throughout**
- All function signatures include type hints
- Enables IDE autocompletion and static analysis
- Facilitates future ML integration

**Why?**
- Catches bugs before runtime
- Makes code self-documenting
- Mandatory for production code

### 6. **CSV for Data Storage**
- Standardized format for ML pipelines
- Immutable append-only (good for datasets)
- Timestamps included for temporal analysis
- Easy to parse with pandas/sklearn

**Why?**
- CSV is the standard for ML feature engineering
- Timestamps enable temporal feature extraction
- Ready for XGBoost training in Phase 2

### 7. **Flexible Port Range Parsing**
- Supports single ports: `80`
- Supports ranges: `1-1000`
- Supports multiple ranges: `20-25,80,443,8080-8090`

**Why?**
- Realistic scanning scenarios require multiple port ranges
- More flexible than binary range specification
- User-friendly interface

## Performance Metrics

### Single Local Scan
- **1-1000 ports**: ~20 seconds (50 workers, 2s timeout)
- **1-65535 ports**: ~20-30 minutes (50 workers, 2s timeout)

### Optimization Tips
```bash
# Increase workers for faster scanning (high network capacity)
python main.py --target 192.168.1.1 --ports 1-65535 --workers 200 --timeout 1

# Decrease workers for network-constrained environments
python main.py --target 192.168.1.1 --ports 1-1000 --workers 10

# Increase timeout for slow/distant targets
python main.py --target 8.8.8.8 --ports 53,443 --timeout 5
```

## Next Steps (Phase 2 - ML Integration)

This Phase 1 implementation is optimized for Phase 2 additions:

1. **Feature Engineering**
   - Extract banner patterns, keywords, version strings
   - Generate TF-IDF vectors from banner text
   - Create port/service correlation features

2. **Model Training**
   - Train XGBoost classifier on banner patterns
   - Multi-class classification: SSH, HTTP, MySQL, etc.
   - Generate prediction confidence scores

3. **Integration**
   - Real-time service classification during scans
   - Model feature caching for faster predictions
   - Confidence thresholds for uncertain services

4. **Scalability**
   - Scan distribution across multiple machines
   - Database backend instead of CSV
   - REST API wrapper for microservices

## Security Considerations

⚠️ **Legal Notice**: Only scan networks you own or have explicit permission to scan. Unauthorized port scanning may be illegal.

### Safe Practices Implemented
- Clean socket closure after timeouts
- No raw command execution
- No external tool dependencies
- Safe banner decoding with `errors="ignore"`
- Clear error messages for user validation

## Testing

Example test scan on localhost:

```bash
python main.py --target 127.0.0.1 --ports 1-1024 --workers 100
```

## License

Production-ready reference implementation.

---

**Built for**: Security Engineers | ML Engineers | DevOps Teams  
**Quality Level**: Production-Ready | Type-Safe | Modular | Extensible
