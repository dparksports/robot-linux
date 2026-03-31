#!/bin/bash
# WARNING: DESTRUCTIVE OPERATION
# Formats the secondary 500GB drive (/dev/sda1) to ext4 and permanently mounts it

set -e # Exit immediately if any command fails

# Ensure root
if [ "$EUID" -ne 0 ]; then
  echo "Please run this script with 'sudo'."
  exit 1
fi

echo "Step 1: Unmounting /dev/sda1 (if currently mounted)..."
umount /dev/sda1 2>/dev/null || true

echo "Step 2: Formatting /dev/sda1 to ext4. This will erase all data!"
mkfs.ext4 -F -L TimeLapseCam /dev/sda1

echo "Step 3: Creating mount point at /media/m27/data..."
mkdir -p /media/m27/data

echo "Step 4: Mounting /dev/sda1..."
mount /dev/sda1 /media/m27/data

echo "Step 5: Setting folder permissions so user 'm27' has full read/write access..."
chown -R m27:m27 /media/m27/data

echo "Step 6: Updating /etc/fstab for persistent mounting across reboots..."
UUID=$(blkid -s UUID -o value /dev/sda1)

if grep -q "$UUID" /etc/fstab; then
    echo "UUID already managed in /etc/fstab. Skipping entry creation."
else
    echo "# Secondary 500GB Data Drive" >> /etc/fstab
    echo "UUID=$UUID /media/m27/data ext4 defaults 0 2" >> /etc/fstab
    echo "Appended new drive to /etc/fstab successfully."
fi

echo ""
echo "=========================================="
echo "SUCCESS! /dev/sda1 is securely formatted."
echo "Storage is entirely wiped, mounted, and ready for your TimeLapseCam at: /media/m27/data"
echo "=========================================="
df -h /media/m27/data
