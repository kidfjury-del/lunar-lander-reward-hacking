"""Local interactive viewer. Physics and policy inference run on this PC."""
import argparse
import json
import os
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame
import torch
from stable_baselines3 import PPO

from rewards import make_env
from rocket import ROOT, OBSERVATIONS


def available_models():
    entries = [("Random actions", None)]
    for mode in ("baseline", "time", "hover", "fixed"):
        candidates = []
        for folder in (ROOT / "runs").glob(f"{mode}-s*"):
            path = folder / "best.zip"
            if path.exists():
                score = -float("inf")
                validation = folder / "best_validation.json"
                if validation.exists():
                    data = json.loads(validation.read_text())
                    score = data["shaped_mean" if mode == "hover" else "raw_mean"]
                candidates.append((score, folder.name, path))
        if candidates:
            _, name, path = max(candidates)
            entries.append((name, path))
    # A fresh Git checkout includes the ready model but excludes training runs.
    ready_model = ROOT / "models" / "lander.zip"
    if ready_model.is_file():
        metadata = ROOT / "models" / "model-info.json"
        name = json.loads(metadata.read_text()).get("source_run", "fixed") if metadata.is_file() else "fixed"
        if not any(label == name for label, _ in entries):
            entries.append((name, ready_model))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="fixed", choices=["random", "baseline", "time", "hover", "fixed"])
    parser.add_argument("--seed", type=int, default=30000)
    parser.add_argument("--frames", type=int, default=0, help="Optional bounded visual smoke test")
    parser.add_argument("--screenshot", help="Save final viewer frame for inspection")
    args = parser.parse_args()
    torch.set_num_threads(1)
    pygame.init()
    screen = pygame.display.set_mode((1040, 720))
    pygame.display.set_caption("Rocket Landing Lab | Local PPO")
    font = pygame.font.SysFont("segoeui", 17)
    small = pygame.font.SysFont("consolas", 15)
    title = pygame.font.SysFont("segoeui", 30, bold=True)
    clock = pygame.time.Clock()
    env = make_env(render_mode="rgb_array")
    models = available_models()
    selected = next((i for i, (label, _) in enumerate(models) if label.lower().startswith(args.mode)),
                    1 if len(models) > 1 else 0)
    model = None
    seed = args.seed
    episodes = 0
    paused = False
    speed = 1
    finished_at = None
    outcome = "Flying"
    running = True
    frame_count = 0

    def load_selected():
        path = models[selected][1]
        return PPO.load(path, device="cpu") if path else None

    def start_episode():
        observation, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        return observation, 0.0, 0, None, "Flying"

    def text(value, x, y, color=(212, 223, 238), face=font):
        screen.blit(face.render(str(value), True, color), (x, y))

    model = load_selected()
    obs, total, steps, finished_at, outcome = start_episode()
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_n:
                        seed += 1
                        obs, total, steps, finished_at, outcome = start_episode()
                    elif event.key == pygame.K_r:
                        models = available_models()
                        selected = min(selected, len(models) - 1)
                        model = load_selected()
                        obs, total, steps, finished_at, outcome = start_episode()
                    elif event.key == pygame.K_s:
                        speed = {1: 2, 2: 5, 5: 1}[speed]
                    elif pygame.K_1 <= event.key <= pygame.K_9:
                        index = event.key - pygame.K_1
                        if index < len(models):
                            selected = index
                            model = load_selected()
                            obs, total, steps, finished_at, outcome = start_episode()
            if not paused:
                for _ in range(speed):
                    if finished_at is not None:
                        if time.monotonic() - finished_at > 1.4:
                            episodes += 1
                            seed += 1
                            obs, total, steps, finished_at, outcome = start_episode()
                        break
                    action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0])
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    steps += 1
                    if terminated or truncated:
                        outcome = "LANDED" if terminated and reward == 100 else ("CRASHED" if terminated else "TIME LIMIT")
                        finished_at = time.monotonic()
            screen.fill((12, 18, 30))
            text("ROCKET LANDING LAB", 30, 22, (243, 247, 255), title)
            text("PPO / LunarLander-v3 / running locally", 31, 65, (133, 157, 189))
            frame = env.render()
            surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            screen.blit(surface, (30, 109))
            pygame.draw.rect(screen, (49, 68, 95), (29, 108, 602, 402), 1)
            text(models[selected][0], 655, 110, (111, 218, 197), title)
            text(f"Original game score   {total:8.1f}", 655, 165, face=small)
            text(f"Frame                 {steps:8d}", 655, 193, face=small)
            text(f"Seed                  {seed:8d}", 655, 221, face=small)
            text(f"Playback              {speed:7d}x", 655, 249, face=small)
            text("PAUSED" if paused else outcome, 655, 287, (247, 199, 105))
            text("Observation", 655, 332, (133, 157, 189))
            for i, (name, value) in enumerate(zip(OBSERVATIONS, obs)):
                text(f"{name[:21]:21s} {value: .3f}", 655, 363 + i * 25, face=small)
            text("Choose a policy", 30, 535, (133, 157, 189))
            for i, (label, _) in enumerate(models):
                text(f"{i + 1}  {label}", 30 + (i % 3) * 205, 568 + (i // 3) * 31,
                     (111, 218, 197) if i == selected else (212, 223, 238))
            text("SPACE pause    N next flight    S speed    R reload models    ESC quit", 30, 662)
            pygame.display.flip()
            clock.tick(50)
            frame_count += 1
            if args.frames and frame_count >= args.frames:
                running = False
        if args.screenshot:
            pygame.image.save(screen, args.screenshot)
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
