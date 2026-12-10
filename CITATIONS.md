# Citations

Each entry has a **Status** line from a check on 2026-12-28 (automated page fetches). "Checked" covers only the details named there. Open items are left as TODO; please confirm them by hand before publishing. No code from any of these works was copied.

## Closest related work

1. **LOUPE**
   C. D. Bahadir, A. Q. Wang, A. V. Dalca, M. R. Sabuncu. *Deep-learning-based Optimization of the Under-sampling Pattern in MRI.* IEEE Transactions on Computational Imaging, 2020. arXiv:1907.11374.
   IEEE page (checked against a pasted copy): volume 6, pp. 1139-1152, published 3 July 2020. DOI: 10.1109/TCI.2020.3006727.
   Earlier version: C. D. Bahadir, A. V. Dalca, M. R. Sabuncu. *Learning-based Optimization of the Under-sampling Pattern in MRI.* arXiv:1901.01960. The arXiv page says "Accepted as a conference paper in IPMI". TODO: confirm year (expected 2019) and proceedings details.
   **Status:** journal version checked (Crossref, arXiv). The full arXiv texts confirm the sparsity mechanisms described in the README (journal: normalization layer; earlier version: sparsity penalty). IPMI year and proceedings not checked.

2. **Optical mask + classifier**
   E. Bezzam, M. Vetterli, M. Simeoni. arXiv:2211.12864. The arXiv listing is titled *Privacy-Enhancing Optical Embeddings for Lensless Classification*. TODO: confirm the exact published title ("Learning Privacy-Enhancing Optical Embeddings with a Programmable Mask" may be another version) and the venue.
   **Status:** title, authors and arXiv id checked; the arXiv page says "under review". Published venue not checked.

3. **SACoD**
   Y. Fu, Y. Zhang, Y. Wang, Z. Lu, V. Boominathan, A. Veeraraghavan, Y. Lin. *SACoD: Sensor Algorithm Co-Design Towards Efficient CNN-powered Intelligent PhlatCam.* ICCV 2021, pp. 5148-5157. DOI: 10.1109/ICCV48922.2021.00512.
   **Status:** checked against Crossref (title, authors, venue, DOI, pages; an earlier draft had pages 5168-5177). CVF page not loaded.

4. **Single-pixel camera under photon noise**
   Y. Lu, T. Seets, F. Gutierrez-Barragan, E. Ahmadi, A. Velten. *An approach to Physics Based Single Photon Vision System Design.* arXiv:2307.15184 (first posted July 2023 under the title *Sparsity aware coding for single photon sensitive vision using Selective Sensing*; latest version v8 at the time of checking).
   TODO: venue, if any (none stated on the arXiv page).
   **Status:** title, authors, arXiv id and versions checked.

## Used in the web page, "Where is this idea used?"

9. **Compressed SENSE in routine practice**
   E. Sartoretti, T. Sartoretti, C. Binkert, A. Najafi, A. Schwenk, M. Hinnen, L. van Smoorenburg, B. Eichenberger, S. Sartoretti-Schefer. *Reduction of procedure times in routine clinical practice with Compressed SENSE magnetic resonance imaging technique.* PLOS ONE 14(4): e0214887, 2019. PMCID PMC6461228, PMID 30978232. DOI: 10.1371/journal.pone.0214887. Retrospective study on a 1.5 T scanner; the abstract reports scan times shortened by 20.2% and procedure times by 16% on average. Link used: https://pmc.ncbi.nlm.nih.gov/articles/PMC6461228.
    **Status:** checked (Crossref, PLOS article text, Europe PMC for PMID and PMCID). The PMC page itself was not loaded.
10. **Siemens Healthineers compressed sensing page**
    https://www.siemens-healthineers.com/magnetic-resonance-imaging/clinical-specialities/compressed-sensing (vendor marketing page; the text describes sparse sampling with iterative reconstruction and does not say whether the pattern is designed or learned; the page loaded on 2026-12-28 and does not mention a learned pattern).
    **Status:** checked.
11. **Philips Ingenia 1.5T Evolution page**
    Philips product page (German-language Austrian site, text pasted by the project owner): says Compressed SENSE makes scans up to 50% faster at nearly the same image quality, compared with Philips scans without Compressed SENSE. Vendor claim. TODO: exact URL and date accessed.
    **Status:** NOT checked. The Austrian page was not found. Replace with a URL you have opened, or remove the claim from the web page.

## Background

5. **Chakrabarti 2016**. A. Chakrabarti. *Learning Sensor Multiplexing Design through Back-propagation.* NIPS 2016. arXiv:1605.07078.
   **Status:** checked on arXiv (the venue is from the arXiv comment).
6. **Jang et al. 2017**. E. Jang, S. Gu, B. Poole. *Categorical Reparameterization with Gumbel-Softmax.* arXiv:1611.01144. TODO: venue (expected ICLR 2017).
   **Status:** title, authors and arXiv id checked; venue not checked.
7. **Maddison et al. 2017**. C. J. Maddison, A. Mnih, Y. W. Teh. *The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables.* arXiv:1611.00712. TODO: venue (expected ICLR 2017).
   **Status:** title, authors and arXiv id checked; venue not checked.
8. **MNIST**. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-based learning applied to document recognition.* Proceedings of the IEEE 86, pp. 2278-2324, 1998. DOI: 10.1109/5.726791. MNIST is also distributed by Yann LeCun's site; TODO: confirm the URL and license wording.
   **Status:** paper title, venue, year, volume and pages checked (Semantic Scholar, not the publisher). MNIST URL and license not checked (site refused the connection).
