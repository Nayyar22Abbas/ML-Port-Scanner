"""
Utility Functions Module

Provides helpers for CSV data handling, logging, and data formatting.
"""

import csv
import os
from datetime import datetime
from typing import Dict, Any


def ensure_csv_header(csv_path: str) -> None:
    """
    Ensure the CSV file exists with proper headers.
    Creates file with headers if it doesn't exist.
    
    Args:
        csv_path (str): Path to the CSV file
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['port', 'banner', 'timestamp'])
            writer.writeheader()


def save_to_csv(csv_path: str, port: int, banner: str) -> None:
    """
    Append a scan result to the CSV file.
    
    Args:
        csv_path (str): Path to the CSV file
        port (int): Port number
        banner (str): Service banner
    """
    ensure_csv_header(csv_path)
    
    timestamp = datetime.now().isoformat()
    
    with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['port', 'banner', 'timestamp'])
        writer.writerow({
            'port': port,
            'banner': banner,
            'timestamp': timestamp
        })


def format_output(port: int, banner: str) -> str:
    """
    Format port and banner for console output.
    
    Args:
        port (int): Port number
        banner (str): Service banner
    
    Returns:
        str: Formatted output string
    """
    return f"[+] Port {port} is OPEN\n    Banner: {banner}"


def get_csv_stats(csv_path: str) -> Dict[str, Any]:
    """
    Get statistics about the banners.csv file.
    
    Args:
        csv_path (str): Path to the CSV file
    
    Returns:
        Dict: Statistics including row count and unique ports
    """
    if not os.path.exists(csv_path):
        return {'rows': 0, 'unique_ports': 0}
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            rows = list(reader)
            unique_ports = set(row['port'] for row in rows if 'port' in row)
            
            return {
                'rows': len(rows),
                'unique_ports': len(unique_ports)
            }
    except Exception as e:
        return {'error': str(e)}
