"use client";
import { useRef } from "react";
import { D, STRATEGIES } from "@/lib/data";

const REPO_URL = process.env.NEXT_PUBLIC_REPO_URL;

export default function About() {
  const ref = useRef<HTMLDialogElement>(null);
  const sh = D.shared_settings;
  return (
    <>
      <button type="button" className="btn about-btn" onClick={() => ref.current?.showModal()}>About this experiment</button>
      <dialog
        ref={ref}
        className="about"
        aria-labelledby="about-title"
        onClick={(e) => { if (e.target === ref.current) ref.current?.close(); }}
      >
        <div className="about-head">
          <h2 id="about-title">About this experiment</h2>
          <button type="button" className="btn" onClick={() => ref.current?.close()} aria-label="Close">Close</button>
        </div>
        <p>
          This is a small educational re-implementation of an existing idea (jointly learning a sensor sampling mask and a classifier). It is not a new method. I built it to understand the idea and to explain it clearly.
        </p>
        <h3>Setup</h3>
        <ul>
          <li>MNIST: 60,000 training images, of which {D.val_size.toLocaleString("en-US")} are held out for validation, and 10,000 test images.</li>
          <li>A small network ({sh.hidden} hidden units), learning rate {sh.lr}, {sh.epochs} epochs, the same for every strategy. A pixel that is not kept is set to 0.</li>
          <li>Budgets of 1, 2, 5, 10, 25 and 100% of the 784 pixels; {D.seeds} seeds each.</li>
          <li>Only the pixel count and, in a separate section, additive Gaussian noise are simulated: no optics.</li>
        </ul>
        <h3>The six strategies</h3>
        <ul>
          {STRATEGIES.map((s) => (<li key={s.id}><strong>{s.label}:</strong> {s.short}.</li>))}
        </ul>
        <h3>Protocol</h3>
        <ul>
          <li>Choices were made on the validation set. The test set was read several times, and no method choice was based on its results.</li>
          <li>Only the learned method&rsquo;s penalty ({D.learned_settings.penalty}) and final temperature ({D.learned_settings.temp_end}) were tuned.</li>
          <li>All code was written from scratch for this project. License: MIT.{REPO_URL && <> <a href={REPO_URL} rel="noopener noreferrer">Source</a>.</>}</li>
        </ul>
      </dialog>
    </>
  );
}
