"""
Banner Grabber Module

Retrieves service banners from open ports.
Handles timeouts and services that don't respond with banners.
"""

import socket
from typing import Optional


def grab_banner(target: str, port: int, timeout: int = 2) -> Optional[str]:
    """
    Attempt to grab a service banner from an open port.
    
    Args:
        target (str): Target IP address
        port (int): Port number
        timeout (int): Connection and receive timeout in seconds (default: 2)
    
    Returns:
        Optional[str]: Banner string if received, None if no response or error occurs
    """
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        
        # Attempt to connect
        sock.connect((target, port))
        
        # Attempt to receive banner (up to 1024 bytes)
        try:
            banner_bytes = sock.recv(1024)
            sock.close()
            
            # Safely decode using errors="ignore"
            banner = banner_bytes.decode('utf-8', errors='ignore').strip()
            return banner if banner else None
            
        except socket.timeout:
            sock.close()
            return None
        
    except (socket.error, ConnectionRefusedError, OSError):
        return None


def get_banner_safe(target: str, port: int, timeout: int = 2) -> str:
    """
    Get the banner from a port, returning a default message if none found.
    
    Args:
        target (str): Target IP address
        port (int): Port number
        timeout (int): Connection timeout in seconds (default: 2)
    
    Returns:
        str: Banner string or "<No response>" if no banner received
    """
    banner = grab_banner(target, port, timeout)
    return banner if banner else "<No response>"
