import About from "@/components/About";
import Lab from "@/components/Lab";
import Noise from "@/components/Noise";
import { D, SHUFFLE, label, pct } from "@/lib/data";

const REPO_URL = process.env.NEXT_PUBLIC_REPO_URL;
const VERIFY = <span className="verify">verify before publishing</span>;

export default function Page() {
  const sh = SHUFFLE;
  const shufRows = sh.summary;
  const minMean = Math.min(...shufRows.map((r) => r.mean));
  const maxMean = Math.max(...shufRows.map((r) => r.mean));
  const maxRun = Math.max(...shufRows.map((r) => r.max));
  const minRun = Math.min(...shufRows.map((r) => r.min));
  const how = (
    <>

          <details open>
            <summary>The exam page</summary>
            <p>
              Think of an exam page you are allowed to read only 10 percent of. If you must decide before the exam which sentences to read, you would not pick them at random, and not evenly spaced either. You would pick the places that tend to tell you the most. That is the task: choose the pixels that carry the most information about which digit it is.
            </p>
          </details>
          <details>
            <summary>Why a dimmer and not a switch</summary>
            <p>
              A pixel can only be kept or dropped, and a yes/no choice has no slope to learn from. So during training each pixel gets a dimmer between 0 and 1 (a sigmoid of its learnable score divided by a temperature). The classifier sees the dimmed image, and its mistakes tell each score whether to go up or down. The temperature is lowered from 1.0 to {D.learned_settings.temp_end} while training, which pushes every dimmer toward fully on or fully off, and a penalty (weight {D.learned_settings.penalty}) pulls the total amount of light toward the budget.
            </p>
          </details>
          <details>
            <summary>From scores to a mask</summary>
            <p>
              At the end the k highest-scoring pixels are kept and all others are dropped. A fresh classifier is trained from scratch on only those pixels, with the same training as every other strategy, and that one is evaluated on the test digits.
            </p>
          </details>
    </>
  );
  const where = (
    <>

          <p className="muted small">Nothing here claims that this project, or learned masks, are used in any product.</p>
          <h3>In products</h3>
          <ul className="refs">
            <li>
              Compressed sensing MRI is sold in commercial scanners. Siemens Healthineers describes its version as sparse sampling with iterative reconstruction (<a href="https://www.siemens-healthineers.com/magnetic-resonance-imaging/clinical-specialities/compressed-sensing" rel="noopener noreferrer">product page</a>, vendor claims). {VERIFY}
            </li>
            <li>
              Philips offers it as Compressed SENSE; its Ingenia 1.5T Evolution page claims scans up to 50% faster at nearly the same image quality, compared with Philips scans without it (vendor claim). A 2019 PLOS ONE study of routine use on a 1.5 T scanner (Sartoretti et al., PLOS ONE 14(4), e0214887; <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC6461228" rel="noopener noreferrer">full text</a>) reported on average 20.2% shorter scan times and 16% shorter procedure times. None of these sources describes the sampling pattern as learned. {VERIFY}
            </li>
          </ul>
          <h3>In research: learned sampling patterns</h3>
          <ul className="refs">
            <li>Learning the sampling pattern together with the reconstruction in MRI: LOUPE (Bahadir, Wang, Dalca, Sabuncu; <a href="https://arxiv.org/abs/1907.11374" rel="noopener noreferrer">arXiv 1907.11374</a>, IEEE Transactions on Computational Imaging, 2020). {VERIFY}</li>
            <li>Privacy-preserving lensless cameras with learned masks, from EPFL (Bezzam, Vetterli, Simeoni; <a href="https://arxiv.org/abs/2211.12864" rel="noopener noreferrer">arXiv 2211.12864</a>). {VERIFY}</li>
            <li>Sensor and algorithm co-design for wearable cameras: SACoD (Fu et al., ICCV 2021, pp. 5148&ndash;5157). {VERIFY}</li>
          </ul>
    </>
  );
  const related = (
    <>

          <ul className="refs">
            <li><strong>LOUPE</strong>: learns an MRI k-space sampling pattern with a reconstruction model under a sparsity constraint. A much bigger setting than this one; its relaxation differs from the penalty used here. <a href="https://arxiv.org/abs/1907.11374" rel="noopener noreferrer">arXiv 1907.11374</a> {VERIFY}</li>
            <li><strong>Bezzam, Vetterli, Simeoni</strong>: optimises an optical mask and a classifier end to end for lensless classification. <a href="https://arxiv.org/abs/2211.12864" rel="noopener noreferrer">arXiv 2211.12864</a> {VERIFY}</li>
            <li><strong>SACoD</strong> (Fu et al., ICCV 2021): co-designs a coded sensor mask and a CNN for a lensless camera. {VERIFY}</li>
            <li><strong>Lu, Seets, Gutierrez-Barragan, Ahmadi, Velten</strong>: a single-pixel camera with a learned sensing matrix under a photon-noise model. <a href="https://arxiv.org/abs/2307.15184" rel="noopener noreferrer">arXiv 2307.15184</a> {VERIFY}</li>
            <li><strong>Background</strong>: Chakrabarti 2016 (learning sensor multiplexing by back-propagation); Jang et al. 2017 (Gumbel-softmax); Maddison et al. 2017 (the concrete distribution); MNIST (LeCun et al.). {VERIFY}</li>
          </ul>
          <p className="small muted">All code in this project was written from scratch; no code from these works was used.</p>
    </>
  );
  const shuffle = (
    <>

          <p>
            When the labels are shuffled, the model falls back to guessing the most common digit, so accuracy slightly above 10 percent is expected, and random masks show the same effect.
          </p>
          <p>
            Always guessing digit {sh.majority_class} scores {pct(sh.majority_class_test_acc, 2)}% on the test set. The means below are {pct(minMean)}% to {pct(maxMean)}% ({sh.summary[0].n} seeds each); single runs go from {pct(minRun)}% to {pct(maxRun)}%.
          </p>
          <div className="tablewrap">
            <table className="data">
              <caption>Test accuracy (%) with shuffled training labels</caption>
              <thead><tr><th scope="col">Strategy</th><th scope="col">Budget</th><th scope="col">Mean</th><th scope="col">Min</th><th scope="col">Max</th></tr></thead>
              <tbody>
                {shufRows.map((r) => (
                  <tr key={`${r.strategy}${r.budget_percent}`}>
                    <th scope="row">{label(r.strategy)}</th><td>{r.budget_percent}%</td><td>{pct(r.mean)}</td><td>{pct(r.min)}</td><td>{pct(r.max)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
    </>
  );
  return (
    <>
      <a href="#main" className="skip">Skip to content</a>
      <header className="hero">
        <About />
        <h1>Which pixels should a camera keep?</h1>
        <p className="sub">A small experiment on learning what to record, explained step by step.</p>
      </header>
      <main id="main">
        <section aria-labelledby="h-lab" className="lab">
          <h2 id="h-lab" className="sr-only">Try it</h2>
          <p className="lead">
            A sensor may keep only some of the 784 pixels of a digit. Set a budget, pick how the pixels are chosen, then look, guess, or draw your own.
          </p>
          <Lab
            learn={[
              { id: "how", title: "How it works", node: how },
              { id: "shuffle", title: "Shuffled labels", node: shuffle },
              { id: "where", title: "Where is this idea used?", node: where },
              { id: "related", title: "Related work", node: related },
            ]}
          />
        </section>





        <Noise />

        <section aria-labelledby="h-limits">
          <h2 id="h-limits">Limits</h2>
          <ul className="limits">
            <li><strong>One small dataset.</strong> MNIST is a toy problem, and masks learned on digits may not transfer to other images.</li>
            <li><strong>Very simple physics.</strong> Only a pixel count and additive Gaussian noise without clipping are simulated: no optics, no sensor noise model, no pixel size and no reconstruction. Real sensors have physical limits that are not modelled.</li>
            <li><strong>Uneven tuning.</strong> Only the learned method&rsquo;s mask-specific hyperparameters (penalty, final temperature) were tuned, on validation data. The L1 path settings and the lr/epoch grid are not exhaustive, and every strategy picked the grid&rsquo;s edge.</li>
            <li><strong>Test set use.</strong> The test set was read several times over the course of the project. No method choice was based on test results. The noise experiment was designed after those results had been seen, so this test set is not a fresh one.</li>
            <li><strong>The digit &ldquo;1&rdquo; explanation is an interpretation, not a tested result.</strong> The per-class numbers fit the idea that &ldquo;1&rdquo; (the most common training label, a compact cluster) pushes shuffled-label accuracy above 10%. I found no sign of a leak.</li>
            <li><strong>The Draw demo is a demo.</strong> It runs one trained model per strategy and budget (first seed). A hand-drawn digit is not an MNIST digit, so its predictions say little about accuracy; the numbers above do.</li>
            <li><strong>Seeds and settings matter</strong>, most visibly at 1%. Reproducibility was checked on one machine only.</li>
          </ul>
        </section>
      </main>
      <footer>
        <p>
          {REPO_URL ? <>Source: <a href={REPO_URL} rel="noopener noreferrer">{REPO_URL}</a></> : <>Source repository: link to be added when it is published</>} · License: MIT · A learning experiment, not a product or a research claim.
        </p>
      </footer>
    </>
  );
}
