# VPS Deployment Guide: Ubuntu + MT5 Python Bot

Since the `MetaTrader5` Python library uses Windows inter-process communication to talk to the MetaTrader 5 terminal, **both Python and MT5 must run inside Wine** on an Ubuntu Linux VPS. You cannot use the native Linux Python to run this bot.

Your VPS specs (4GB RAM, 2 CPU, 40GB Storage) are perfectly fine for this setup.

Here is the step-by-step guide to deploying your bot:

## 1. Initial VPS Setup & GUI Installation
MT5 requires a graphical interface. We will install XFCE (a lightweight desktop environment) and XRDP (to connect via Remote Desktop).

SSH into your VPS and run:
```bash
sudo apt update && sudo apt upgrade -y

# Install lightweight desktop and RDP server
sudo apt install xfce4 xfce4-goodies -y
sudo apt install xrdp -y

# Configure XRDP to use XFCE
echo xfce4-session > ~/.xsession
sudo systemctl enable xrdp
sudo systemctl restart xrdp

# Open RDP port
sudo ufw allow 3389/tcp
```

## 2. Connect via Remote Desktop
1. Open **Remote Desktop Connection** on your Windows PC.
2. Enter your VPS IP address and connect.
3. Log in with your VPS username and password.
4. You should now see the XFCE desktop. *Open a terminal from this desktop for the remaining steps.*

## 3. Install Wine
Wine is a compatibility layer that runs Windows applications on Linux.

```bash
sudo dpkg --add-architecture i386
sudo mkdir -pm755 /etc/apt/keyrings
sudo wget -O /etc/apt/keyrings/winehq-archive.key https://dl.winehq.org/wine-builds/winehq.key
sudo wget -NP /etc/apt/sources.list.d/ https://dl.winehq.org/wine-builds/ubuntu/dists/$(lsb_release -cs)/winehq-$(lsb_release -cs).sources

sudo apt update
sudo apt install --install-recommends winehq-staging -y
```

> **Troubleshooting the "Debugger found" error:** If you ever see an error during MT5 installation saying "A debugger has been found running...", this is a known conflict between MT5's anti-cheat mechanism and standard Wine. Using `winehq-staging` (instead of stable) usually prevents this.

## 4. Install Windows Python (Inside Wine)
You **must** use the Windows version of Python.

```bash
# Download Python installer (3.10 is recommended for MT5 compatibility)
wget https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe

# Run the installer via Wine
wine python-3.10.11-amd64.exe
```
**IMPORTANT:** When the Python installer GUI opens, **check the box that says "Add Python 3.10 to PATH"** before clicking Install.

## 5. Install MetaTrader 5
```bash
# Download MT5 installer
wget https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe

# Run the installer
wine mt5setup.exe
```
Follow the graphical prompts to install MT5. Once installed, it will automatically open. Log into your broker account in MT5 and make sure "Allow Algo Trading" is enabled in the MT5 Tools -> Options.

## 6. Transfer Code & Install Dependencies
Transfer your `newbotclaude` folder to your VPS (via standard `git clone` or tools like FileZilla/SCP).

Navigate to your bot's folder in the terminal:
```bash
cd /path/to/newbotclaude

# Verify wine python works
wine python --version

# Install all dependencies into the Wine Python environment
wine python -m pip install -r requirements.txt

# Download TextBlob corpora (as per your README)
wine python -m textblob.download_corpora
```

## 7. Run the Bot
Keep the MT5 application open in the background of your RDP session.

In the terminal, run:
```bash
wine python main.py
```

### Optional: Running continuously in the background
Since you need the GUI active for MT5 to execute trades, you can simply keep MT5 and your terminal running inside the RDP session, and disconnect (do not log out, just close the RDP window). The session will stay alive and the bot will continue trading.
