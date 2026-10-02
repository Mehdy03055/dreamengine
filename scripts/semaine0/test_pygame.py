# /// script
# requires-python = ">=3.11"
# dependencies = ["pygame>=2.5"]
# ///
"""Étape 0.3 de docs/PLAN.md : vérifie qu'une fenêtre Pygame s'ouvre (WSLg sous WSL).

Lancement : uv run scripts/semaine0/test_pygame.py
"""

import sys

import pygame

pygame.init()
ecran = pygame.display.set_mode((512, 512))
pygame.display.set_caption("DreamEngine : test WSLg")
couleurs = [(220, 40, 40), (40, 200, 60), (40, 90, 220), (240, 200, 30)]
horloge = pygame.time.Clock()
for i in range(3 * 30):  # environ 3 secondes
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            break
    ecran.fill((15, 15, 15))
    for k, c in enumerate(couleurs):
        x = (i * 4 + k * 128) % 512
        pygame.draw.rect(ecran, c, (x, 64 + k * 112, 64, 64))
    pygame.display.flip()
    horloge.tick(30)
pilote = pygame.display.get_driver()
pygame.quit()
if pilote in ("offscreen", "dummy"):
    sys.exit(f"ÉCHEC : aucun écran disponible (pilote vidéo : {pilote}). WSLg ne fonctionne pas.")
print(f"Fenêtre Pygame OK (pilote vidéo : {pilote})")
