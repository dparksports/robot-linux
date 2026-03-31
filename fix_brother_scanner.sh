#!/bin/bash

# Fix 1: Copy Brother drivers (from /usr/lib64 to multiarch /usr/lib/x86_64-linux-gnu where Ubuntu 22.04 expects them)
echo "Copying brother driver libraries to Ubuntu 22.04 multiarch directories..."
sudo cp -v -d /usr/lib64/sane/libsane-brother* /usr/lib/x86_64-linux-gnu/sane/
sudo cp -v -d /usr/lib64/libbrscandec3.so* /usr/lib/x86_64-linux-gnu/

# Fix 2: Create a udev rule to allow normal users to access the USB scanner without needing root
echo "Creating udev rule for Brother MFC-9320CW (04f9:021c)..."
echo 'ATTRS{idVendor}=="04f9", ATTRS{idProduct}=="021c", MODE="0664", GROUP="scanner", ENV{libsane_matched}="yes"' | sudo tee /etc/udev/rules.d/59-brother-scanner.rules > /dev/null

echo "Reloading udev rules..."
sudo udevadm control --reload-rules
sudo udevadm trigger

echo "Done! Please try running 'scanimage -L' as your normal user."
