# ST1504 CA2: Generative Models and Reinforcement Learning

**We taught computers to do two things: draw small pictures when asked for a type of object, and swing a pendulum upright when gravity changes.**

This is a deep learning coursework project built in PyTorch. Each part goes through the same steps: build a simple first version (the *baseline*), try one change at a time to see what helps (the *experiments*), then test the best version properly (the *final evaluation*).

| Part | The question, in plain words | What we built |
| --- | --- | --- |
| **A. Making pictures** | Can a computer draw a 32 × 32 picture of a cat, a ship or a truck when we ask for one? | A conditional VAE and a conditional GAN, trained on CIFAR-10 |
| **B. Learning by trying** | Can a computer learn to swing a pendulum upright, even when gravity is stronger, weaker or reversed? | Deep Q-Network (DQN) agents in Gymnasium's `Pendulum-v1` |

```mermaid
flowchart LR
    A["1. Baseline<br/>a simple first model"] --> B["2. Experiments<br/>change one thing at a time"]
    B --> C["3. Pick the best version"]
    C --> D["4. Final evaluation<br/>repeated runs, fixed seeds"]
```

---

## Part A: Making pictures

### The data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) is a set of 60,000 tiny colour photos, each 32 × 32 pixels, in 10 classes: airplane, car, bird, cat, deer, dog, frog, horse, ship and truck. The models learn from these photos, then try to make new ones.

"Conditional" means we can tell the model which class we want. Ask for "ship" and it should draw a ship.

### Model 1: the conditional VAE

> **ELI5:** Imagine describing a photo to a friend in a few words, then asking them to draw it from your description. The VAE learns both jobs: how to squash a picture into a short "description", and how to draw a picture back from it.

```mermaid
flowchart LR
    I["Real photo"] --> E["Encoder<br/>squashes the photo"]
    L1["Class label<br/>e.g. 'cat'"] --> E
    E --> Z["Short code<br/>(latent vector)"]
    Z --> D["Decoder<br/>draws it back"]
    L1 --> D
    D --> O["Rebuilt photo"]
```

To make a brand new picture, we skip the encoder, pick a random code, give the decoder a class label, and let it draw. The technical name for the short code is the **latent vector** (128 numbers in the baseline). Training mixes two goals: the rebuilt photo should look like the original (**reconstruction loss**), and the codes should stay tidy and evenly spread so random codes still make sense (**KL divergence**).

### Model 2: the conditional GAN

> **ELI5:** A forger and a detective play a game. The forger (the **generator**) paints fake pictures. The detective (the **discriminator**) looks at real and fake pictures and guesses which is which. Every round, both get a little better, until the fakes are hard to spot.

```mermaid
flowchart LR
    N["Random noise"] --> G["Generator<br/>(the forger)"]
    C["Class label<br/>e.g. 'ship'"] --> G
    G --> F["Fake picture"]
    R["Real picture"] --> DI["Discriminator<br/>(the detective)"]
    F --> DI
    C --> DI
    DI --> V{"Real or fake?"}
    V -. "feedback" .-> G
    V -. "feedback" .-> DI
```

The full layer-by-layer design:

![Conditional DCGAN architecture](images/gan-conditional-overview-academic.png)

### What we tried

We changed one thing at a time and compared it with the baseline.

| Model | Experiments |
| --- | --- |
| **VAE** | Size of the short code, how strongly the codes are kept tidy (β-VAE), deeper networks, colour vs greyscale, extra hand-made label features, data augmentation |
| **GAN** | Different learning speeds for forger and detective (TTUR), softer "real" labels (label smoothing), spectral normalisation, colour vs greyscale, extra label features, data augmentation, plus deeper and residual designs and AC-GAN |

Not every change helped. The point was to measure each one fairly, not to prove that all of them work.

### How we scored the pictures

Pictures are hard to grade, so we used two scores:

- **FID (Fréchet Inception Distance):** compares a pile of generated pictures with a pile of real ones, using another trained network to describe them. **Lower is better.** Think of it as "how far the fakes are from the real thing".
- **NMI (Normalised Mutual Information):** a separate classifier guesses what each generated picture shows, and NMI checks how well that matches the class we asked for. **0 means no link, 1 means a perfect match.** It measures "does the model listen to the label?", not how pretty the picture is.

### Results

| Model | NMI ↑ (mean ± std) | FID ↓ |
| --- | ---: | ---: |
| Conditional VAE | 0.1177 ± 0.0103 | 179.66 |
| Conditional GAN | **0.1982 ± 0.0109** | **122.69** |

**In plain words:** the GAN won on both scores. Its pictures were closer to real photos, and it followed the requested class about 68% better than the VAE. But both scores are low in absolute terms. The pictures are blurry, and the model often draws a similar scene whatever class you ask for.

Here are the first six pictures the final GAN made for each class:

![Pictures generated by the final GAN, six per class](images/gan-final-samples.png)

<details>
<summary>How these numbers were measured</summary>

Each model made 1,000 pictures per run, 100 per class. NMI uses the same classifier over three generation seeds (`123`, `456`, `789`). These are three samples from the same trained models, not three separate training runs. FID uses seed `123`, with 1,000 generated and 1,000 real validation pictures. That is a small sample for FID, so treat the gap as a direction, not an exact size.

The numbers are saved notebook outputs from [`vae_gan_comparison.ipynb`](notebooks/part_a/vae_gan_comparison.ipynb). Numbers in the separate experiment result files may differ.
</details>

---

## Part B: Learning by trying

### The task

> **ELI5:** Picture a stick hanging from a pin. You can push it left or right, but not hard enough to flip it up in one go. You have to swing it back and forth to build speed, then hold it pointing straight up. Nobody tells the computer how. It tries pushes, sees what happens, and slowly learns which push is best in each position.

This is Gymnasium's `Pendulum-v1`. Every step, the agent gets a penalty for being away from upright, for spinning fast, and for pushing hard. So the score (the **return**) is always zero or below, and **closer to zero is better**.

We tested four kinds of gravity:

| Setting | Gravity | What it feels like |
| --- | ---: | --- |
| Standard | `g = 10` | Normal Earth gravity |
| Zero gravity | `g = 0` | Nothing pulls the stick down |
| Anti-gravity | `g = -10` | Gravity pulls upward |
| Supergravity | `g = 15` | Gravity is 50% stronger |

### How the agent learns (DQN)

> **ELI5:** The agent keeps a guess of "how good is each push from here?" It tries pushes, writes down what happened in a notebook, and every so often studies random pages from that notebook to improve its guesses.

```mermaid
flowchart LR
    S["See the pendulum<br/>(angle and speed)"] --> Q["Q-network guesses a score<br/>for each possible push"]
    Q --> A["Pick a push<br/>(usually the best,<br/>sometimes random)"]
    A --> E["Pendulum moves,<br/>agent gets a reward"]
    E --> M["Save it in memory<br/>(replay buffer)"]
    M --> T["Learn from a random<br/>batch of old moments"]
    T --> Q
    E --> S
```

The technical pieces, in order: a **Q-network** that scores each action; **epsilon-greedy** exploration, so it sometimes tries a random push; an **experience replay** buffer, the "notebook"; and a **target network**, a slowly updated copy that keeps learning steady.

The pendulum's push can be any number from -2 to 2, but DQN needs a short menu of choices. So we split the range into fixed options. The baseline uses **5 pushes**: -2, -1, 0, 1, 2.

![DQN architecture](images/dqn-architecture.png)

### What we tried

We compared the 5-push baseline with **Double DQN**, **Dueling DQN**, **Double Dueling DQN**, and plain DQN with a finer menu of **9 pushes**. Variants were trained with 3 seeds each, the chosen final setup with 5 seeds, and every training run had 100,000 steps.

### Results

| Gravity | Baseline DQN (5 pushes) | Final DQN (9 pushes), mean ± std |
| --- | ---: | ---: |
| Standard, `g = 10` | -133.64 | -135.45 ± 2.05 |
| Zero gravity, `g = 0` | -0.08 | -1964.09 ± 107.94 |
| Anti-gravity, `g = -10` | -109.08 | -108.98 ± 0.62 |
| Supergravity, `g = 15` | -268.80 | -463.94 ± 194.26 |

Final values average 5 training seeds, with 20 test episodes per seed.

**In plain words:** the 9-push version looked best during development, but in the final test it **did not beat the baseline overall**. It matched the baseline in standard and anti-gravity, and did much worse in zero gravity and supergravity. That is an honest negative result: a finer menu of pushes alone did not make the agent more robust to new gravity.

Source: [`rl_improvement.ipynb`](notebooks/part_b/rl_improvement.ipynb).

---

## How the project is organised

Run the notebooks in this order. Each arrow means "run this first".

```mermaid
flowchart TD
    subgraph A["Part A: Making pictures"]
        EDA["vae_gan_eda<br/>look at the data"] --> VB["vae_baseline"]
        EDA --> GB["gan_baseline"]
        VB --> VI["vae_improvement"]
        GB --> GI["gan_improvement"]
        VI --> CMP["vae_gan_comparison<br/>final scores + 1,000 images"]
        GI --> CMP
    end
    subgraph B["Part B: Learning by trying"]
        RB["rl_baseline"] --> RI["rl_improvement"]
    end
```

```text
st1504-ca2/
├── notebooks/
│   ├── part_a/
│   │   ├── vae_gan_eda.ipynb
│   │   ├── vae_baseline.ipynb
│   │   ├── vae_improvement.ipynb
│   │   ├── gan_baseline.ipynb
│   │   ├── gan_improvement.ipynb
│   │   ├── vae_gan_comparison.ipynb
│   │   ├── ptToh5.ipynb          # exports .pt weights to .h5
│   │   ├── *.pt                  # Part A weights loaded by the notebooks
│   │   └── final-images/         # 1,000 generated images, 100 per class
│   └── part_b/
│       ├── rl_baseline.ipynb
│       └── rl_improvement.ipynb
├── model_checkpoints/            # .h5 weights (Part B loads these)
├── models/part_a/                # .h5 exports of the Part A models
├── results/                      # metrics JSON and sample grids
├── images/                       # diagrams used in the notebooks and this README
├── papers/                       # individual research paper and notebooks
└── requirements.txt
```

---

## Run it yourself

### 1. Get the code and make an environment

```bash
git clone https://github.com/pufferfish3e/st1504-ca2.git
cd st1504-ca2
python -m venv .venv
```

Turn the environment on. On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install what the notebooks need

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install jupyterlab ipykernel numpy pandas matplotlib seaborn scikit-learn scipy pillow tqdm
python -m pip install datasets torchmetrics torch-fidelity h5py "gymnasium[classic-control]"
```

If you have an NVIDIA GPU, swap the first PyTorch line for the one from the [PyTorch install page](https://pytorch.org/get-started/locally/).

> `requirements.txt` is the exact list from the original training machine. It pins CUDA builds of PyTorch (`+cu132`) and leaves out Gymnasium, h5py and Jupyter, so use the commands above for a normal install.

### 3. Open the notebooks

```bash
python -m ipykernel install --user --name st1504-ca2 --display-name "ST1504 CA2"
jupyter lab
```

Pick the **ST1504 CA2** kernel. The first run downloads CIFAR-10 from Hugging Face (`uoft-cs/cifar10`), so you need internet.

### Things to know before running

- **Run each notebook from its own folder** (`notebooks/part_a/` or `notebooks/part_b/`). Paths like `../../results` depend on it.
- **Part A** loads `vae_final_best.pt`, `best_gan.pt` and `vae_classifier.pt` from `notebooks/part_a/`, and writes the 1,000 images to `notebooks/part_a/final-images/`.
- **Part B**'s `rl_improvement.ipynb` reads `results/part_b/rl_baseline_results.json`. It loads saved weights by default (`LOAD_PRETRAINED_MODELS = True`). Set it to `False` to train from scratch.
- **Re-running can overwrite** saved results and weights. A fresh run may not reproduce every number exactly.

---

## Words you might see

| Term | Plain meaning |
| --- | --- |
| **Baseline** | The simple first version everything else is compared against |
| **Latent vector** | The short list of numbers a VAE squashes a picture into |
| **Generator / discriminator** | The forger and the detective in a GAN |
| **FID** | How different fake pictures look from real ones. Lower is better |
| **NMI** | How well pictures match the class we asked for. Higher is better |
| **Return** | The total score an agent collects in one try. Closer to zero is better here |
| **Seed** | A starting number for randomness, so a run can be repeated |
| **Q-value** | The agent's guess of how good an action is in a given moment |
