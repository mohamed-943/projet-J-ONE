#!/bin/sh
# Installe le service « sibo » : Sibo démarre tout seul à chaque allumage du robot.
#   sudo bash deploy/installer_sibo.sh            installer et démarrer
#   sudo bash deploy/installer_sibo.sh --retirer  ne plus démarrer Sibo à l'allumage
set -e
cd "$(dirname "$0")"
if [ "$(id -u)" -ne 0 ]; then
    echo "À lancer avec sudo : sudo bash deploy/installer_sibo.sh"; exit 1
fi
if [ "$1" = "--retirer" ]; then
    systemctl disable --now sibo.service || true
    rm -f /etc/systemd/system/sibo.service
    systemctl daemon-reload
    echo "Service sibo retiré : Sibo ne démarre plus tout seul."
    exit 0
fi
install -m 644 sibo.service /etc/systemd/system/sibo.service
systemctl daemon-reload
systemctl enable sibo.service
systemctl restart sibo.service
echo "Service sibo installé et démarré. Sibo démarrera tout seul à chaque allumage."
echo "  état    : systemctl status sibo"
echo "  journal : journalctl -u sibo -f   (ou ~/projet-J-ONE/logs/jone.log)"
echo "  arrêter : sudo systemctl stop sibo    relancer : sudo systemctl restart sibo"
