import socket
import psutil

def get_network_interface():
    """Automatically detect the best network interface for NCCL."""
    interfaces = psutil.net_if_addrs()
    for iface, addrs in interfaces.items():
        for addr in addrs:
            if addr.family == socket.AF_INET and not addr.address.startswith("127."):
                print("yay")
                return iface
                
    print("no")
    return "eth0"  # Fallback

print(get_network_interface())
