/** The Astra orb — her body.
 *
 * A layered 2D-canvas creature: a breathing core, two slow internal energy
 * blobs, a ring of orbital dust, ripples when she listens, and a glow that
 * pulses in sync with her actual speech (each TTS chunk kicks an envelope).
 * Colors and motion lerp continuously — she never "switches", she *becomes*.
 *
 * All state is read inside the animation loop via useAstra.getState(), so
 * the component never re-renders during conversation.
 */

import { useEffect, useRef } from "react";
import { useAstra } from "../store";
import type { VoiceState } from "../lib/types";

type RGB = [number, number, number];

interface Mood {
  color: RGB;
  intensity: number;
  swirl: number; // inner-blob angular speed (rad/s)
  breathe: number; // breathing amplitude
}

const MOODS: Record<VoiceState, Mood> = {
  idle: { color: [201, 168, 106], intensity: 0.4, swirl: 0.25, breathe: 0.028 },
  waking: { color: [111, 179, 255], intensity: 0.75, swirl: 0.5, breathe: 0.02 },
  listening: { color: [111, 179, 255], intensity: 0.9, swirl: 0.55, breathe: 0.015 },
  transcribing: { color: [136, 156, 199], intensity: 0.65, swirl: 1.4, breathe: 0.012 },
  thinking: { color: [158, 158, 170], intensity: 0.7, swirl: 2.2, breathe: 0.012 },
  speaking: { color: [206, 168, 96], intensity: 1.0, swirl: 0.8, breathe: 0.02 },
  error: { color: [226, 106, 106], intensity: 0.7, swirl: 0.4, breathe: 0.02 },
};

interface Particle {
  radius: number; // fraction of R
  speed: number;
  phase: number;
  size: number;
  alpha: number;
  wobble: number;
}

const makeParticles = (count: number): Particle[] =>
  Array.from({ length: count }, (_, i) => ({
    radius: 0.5 + ((i * 37) % 50) / 100, // 0.5..1.0, deterministic spread
    speed: 0.08 + ((i * 13) % 20) / 100,
    phase: (i / count) * Math.PI * 2,
    size: 1 + ((i * 7) % 3),
    alpha: 0.25 + ((i * 11) % 40) / 100,
    wobble: ((i * 17) % 10) / 10,
  }));

const RENDER = 560; // backing-store resolution; CSS scales it

export function Orb({ className }: { className?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const particles = makeParticles(34);
    const ripples: { born: number }[] = [];

    // Live values, lerped toward the current mood every frame.
    let color: RGB = [...MOODS.idle.color];
    let intensity = MOODS.idle.intensity;
    let swirl = MOODS.idle.swirl;
    let angleA = 0;
    let angleB = Math.PI * 0.7;
    let lastRipple = 0;
    let lastTime = performance.now();
    let raf = 0;

    const draw = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;
      const t = now / 1000;

      const { voiceState, pulseAt, paused } = useAstra.getState();
      const mood = MOODS[voiceState] ?? MOODS.idle;

      // Muted: she dims to embers — present, but not listening.
      const targetColor: RGB = paused ? [120, 118, 124] : mood.color;
      const targetIntensity = paused ? 0.22 : mood.intensity;
      const targetSwirl = paused ? 0.1 : mood.swirl;

      // Becoming, not switching: exponential approach to the target mood.
      const k = 1 - Math.exp(-dt * 3.2);
      color = color.map((c, i) => c + (targetColor[i] - c) * k) as RGB;
      intensity += (targetIntensity - intensity) * k;
      swirl += (targetSwirl - swirl) * k;

      // Speech pulse: each TTS chunk kicks the envelope; it decays fast.
      const sincePulse = Date.now() - pulseAt;
      const pulse = voiceState === "speaking" && sincePulse < 400 ? Math.exp(-sincePulse / 160) : 0;

      angleA += swirl * dt;
      angleB -= swirl * 0.8 * dt;

      const W = RENDER;
      const center = W / 2;
      const breathe = 1 + mood.breathe * Math.sin((t * Math.PI * 2) / 6);
      const R = W * 0.27 * breathe * (1 + pulse * 0.07);
      const [r, g, b] = color.map(Math.round);

      ctx.clearRect(0, 0, W, W);
      ctx.globalCompositeOperation = "lighter";

      // 1 — outer halo
      const halo = ctx.createRadialGradient(center, center, R * 0.3, center, center, R * 2.1);
      halo.addColorStop(0, `rgba(${r},${g},${b},${0.14 * intensity + pulse * 0.12})`);
      halo.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = halo;
      ctx.fillRect(0, 0, W, W);

      // 2 — core
      const core = ctx.createRadialGradient(
        center - R * 0.18,
        center - R * 0.22,
        R * 0.05,
        center,
        center,
        R,
      );
      core.addColorStop(0, `rgba(255,250,240,${0.85 * intensity})`);
      core.addColorStop(0.35, `rgba(${r},${g},${b},${0.5 * intensity})`);
      core.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = core;
      ctx.beginPath();
      ctx.arc(center, center, R, 0, Math.PI * 2);
      ctx.fill();

      // 3 — two internal energy blobs, orbiting off-center
      for (const [angle, scale, alpha] of [
        [angleA, 0.34, 0.4],
        [angleB, 0.26, 0.3],
      ] as const) {
        const bx = center + Math.cos(angle) * R * 0.3;
        const by = center + Math.sin(angle) * R * 0.3;
        const blob = ctx.createRadialGradient(bx, by, 0, bx, by, R * scale * 1.9);
        blob.addColorStop(0, `rgba(${r},${g},${b},${alpha * intensity})`);
        blob.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = blob;
        ctx.beginPath();
        ctx.arc(bx, by, R * scale * 1.9, 0, Math.PI * 2);
        ctx.fill();
      }

      // 4 — orbital dust
      for (const p of particles) {
        const angle = p.phase + t * p.speed * (1 + swirl * 0.35);
        const wobble = 1 + 0.05 * Math.sin(t * 0.8 + p.wobble * 7);
        const px = center + Math.cos(angle) * R * (0.62 + p.radius * 0.75) * wobble;
        const py = center + Math.sin(angle) * R * (0.62 + p.radius * 0.75) * wobble;
        ctx.fillStyle = `rgba(${r},${g},${b},${p.alpha * intensity * 0.8})`;
        ctx.beginPath();
        ctx.arc(px, py, p.size * (1 + pulse * 0.6), 0, Math.PI * 2);
        ctx.fill();
      }

      // 5 — listening ripples
      if ((voiceState === "listening" || voiceState === "waking") && now - lastRipple > 1100) {
        ripples.push({ born: now });
        lastRipple = now;
      }
      for (let i = ripples.length - 1; i >= 0; i--) {
        const age = (now - ripples[i].born) / 1600;
        if (age >= 1) {
          ripples.splice(i, 1);
          continue;
        }
        const rr = R * (1.05 + age * 0.85);
        ctx.strokeStyle = `rgba(${r},${g},${b},${0.35 * (1 - age) * intensity})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(center, center, rr, 0, Math.PI * 2);
        ctx.stroke();
      }

      raf = requestAnimationFrame(draw);
    };

    if (reduced) {
      // One calm frame; presence without motion.
      lastTime = performance.now() - 16;
      draw(performance.now());
      cancelAnimationFrame(raf);
      return;
    }

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <canvas
      ref={canvasRef}
      width={RENDER}
      height={RENDER}
      className={className}
      style={{ width: "100%", height: "100%" }}
      aria-hidden
    />
  );
}
