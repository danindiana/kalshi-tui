# Systemd User Units

All unit files are portable templates using `%h` (home directory) and `EnvironmentFile=-%h/.config/kalshi-tui/trader.env`.

## Install (User Systemd)

```bash
mkdir -p ~/.config/systemd/user ~/.config/kalshi-tui ~/.local/share/kalshi-tui
cp .env.example ~/.config/kalshi-tui/trader.env
cp systemd/*.service systemd/*.timer ~/.config/systemd/user/
systemctl --user daemon-reload
```

Choose **one** execution mode (do not run both `auto-trader.timer` and `daemon.service` live at the same time):

- **Timer-driven (oneshot every 10 min):**
  ```bash
  systemctl --user enable --now kalshi-auto-trader.timer
  ```
- **Long-lived asyncio daemon:**
  ```bash
  systemctl --user enable --now kalshi-daemon.service
  ```
- **Passive Maker / Retail-Flow Harvesting (post-only bids, safe `DRY_RUN=1` default):**
  ```bash
  systemctl --user enable --now kalshi-maker.service
  ```

Optional supporting services:

```bash
systemctl --user enable --now kalshi-ob-collector.service
systemctl --user enable --now kalshi-market-collector.service
systemctl --user enable --now kalshi-mock-trader.timer
systemctl --user enable --now kalshi-auto-retrain.timer
```
