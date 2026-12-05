"""
HealthSync - print the address to open the app on a phone (used by HealthSync_Phone.bat).

The phone and the laptop must be on the same Wi-Fi (best: the phone's hotspot).
"""
import socket

PORT = 8501


def main_address():
    """The laptop's address on the network it uses right now (Wi-Fi or hotspot). Nothing is sent."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def all_addresses():
    found = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith(("127.", "169.254.")) and ip not in found:
                found.append(ip)
    except OSError:
        pass
    return found


if __name__ == "__main__":
    main = main_address()
    others = [ip for ip in all_addresses() if ip != main]
    print()
    print("=" * 66)
    print("  HealthSync for phones")
    print("  1. Phone and laptop on the SAME Wi-Fi")
    print("     (best: turn on the phone's hotspot and connect the laptop to it).")
    print("  2. On the phone, open Chrome or Safari and type this address:")
    print()
    if main:
        print(f"         http://{main}:{PORT}")
    else:
        print("         (no network found - connect the laptop to Wi-Fi or the hotspot first)")
    if others:
        print()
        print("     If it does not open, try these instead:")
        for ip in others:
            print(f"         http://{ip}:{PORT}")
    print()
    print("  3. If Windows asks about the firewall, tick BOTH boxes")
    print("     (Private and Public networks) and click 'Allow access'.")
    print("  4. Keep this window open while you use the app. Close it to stop.")
    print("=" * 66)
    print()
