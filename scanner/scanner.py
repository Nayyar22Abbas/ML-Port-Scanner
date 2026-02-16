"""
Port Scanner Module

Performs TCP connect scans on a target IP address across a specified port range.
Uses ThreadPoolExecutor for concurrent scanning.
"""

import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List


def scan_port(target: str, port: int, timeout: int = 2) -> tuple[int, bool]:
    """
    Scan a single port on the target IP.
    
    Args:
        target (str): Target IP address
        port (int): Port number to scan
        timeout (int): Connection timeout in seconds (default: 2)
    
    Returns:
        tuple: (port, is_open) - Returns port number and whether it's open
    """
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        result = sock.connect_ex((target, port))
        sock.close()
        
        return (port, result == 0)
    except socket.error as e:
        return (port, False)


def scan_ports(
    target: str, 
    start_port: int, 
    end_port: int, 
    timeout: int = 2, 
    max_workers: int = 50
) -> List[int]:
    """
    Scan a range of ports on the target IP using concurrent threads.
    
    Args:
        target (str): Target IP address to scan
        start_port (int): Starting port number (inclusive)
        end_port (int): Ending port number (inclusive)
        timeout (int): Connection timeout in seconds (default: 2)
        max_workers (int): Number of concurrent threads (default: 50)
    
    Returns:
        List[int]: List of open port numbers
    """
    open_ports: List[int] = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all port scanning tasks
        future_to_port = {
            executor.submit(scan_port, target, port, timeout): port 
            for port in range(start_port, end_port + 1)
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_port):
            port, is_open = future.result()
            if is_open:
                open_ports.append(port)
    
    return sorted(open_ports)


def validate_target(target: str) -> bool:
    """
    Validate if the target is a valid IP address.
    
    Args:
        target (str): IP address to validate
    
    Returns:
        bool: True if valid IPv4 address, False otherwise
    """
    try:
        socket.inet_aton(target)
        return True
    except socket.error:
        return False


def validate_port_range(start_port: int, end_port: int) -> bool:
    """
    Validate port range.
    
    Args:
        start_port (int): Starting port
        end_port (int): Ending port
    
    Returns:
        bool: True if valid range, False otherwise
    """
    if not (1 <= start_port <= 65535):
        return False
    if not (1 <= end_port <= 65535):
        return False
    if start_port > end_port:
        return False
    return True
