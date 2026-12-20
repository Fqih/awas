# Raspberry Pi setup

Written for Raspberry Pi OS (64-bit) on a Pi 5. The apt package names below
are the usual ones; confirm them on your image if `apt` cannot find one.

## 1. System packages

```bash
sudo apt update
sudo apt install -y python3-venv python3-gi gir1.2-webkit2-4.1
```

`python3-gi` and `gir1.2-webkit2-4.1` are only needed for `awas-desktop`.

## 2. Install

```bash
git clone https://github.com/Fqih/awas.git && cd awas
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install -e '.[detect,desktop]'
```

`--system-site-packages` lets the venv see the system `python3-gi`.

## 3. Model

Put your trained weights at `models/yolo11n_drone.pt`, then:

```bash
python scripts/export_ncnn.py models/yolo11n_drone.pt --imgsz 320
python scripts/benchmark.py models/yolo11n_drone_ncnn_model
```

The benchmark prints median latency and a suggested `budget_hz`.

## 4. Configure

```bash
mkdir -p ~/.config/awas
cp config.example.yaml ~/.config/awas/config.yaml   # edit cameras
cp .env.example .env                                # optional Telegram
```

Never commit `.env`. Create a bot with @BotFather and get your chat id from
@userinfobot.

## 5. Run

```bash
awas --config ~/.config/awas/config.yaml
```

## 6. Desktop launcher

```bash
mkdir -p ~/.local/share/applications ~/.local/share/icons/hicolor/scalable/apps
cp packaging/awas.desktop ~/.local/share/applications/
cp assets/logo.svg ~/.local/share/icons/hicolor/scalable/apps/awas.svg
```

The launcher assumes the repo is at `~/awas`; edit `Exec=` if it is elsewhere.

## 7. Run on boot (headless)

`/etc/systemd/system/awas.service`:

```ini
[Unit]
Description=Awas drone watch
After=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/awas
EnvironmentFile=/home/pi/awas/.env
ExecStart=/home/pi/awas/.venv/bin/awas --config /home/pi/.config/awas/config.yaml
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now awas
```
