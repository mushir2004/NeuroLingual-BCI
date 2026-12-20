Abstract:
Current high-accuracy Brain-Computer Interfaces (BCIs) for text generation rely heavily on invasive 
surgical implants, limiting their accessibility. Non-invasive alternatives using Electroencephalography 
(EEG) struggle with low signal-to-noise ratios, individual brainwave variability, and the absence of clear 
word-boundary markers in continuous thought. This project proposes a novel "Neuro-Lingual Decoding" 
pipeline that translates raw, unsegmented EEG telemetry into open-vocabulary text. Building upon discrete 
vector quantization techniques, we introduce a subject-agnostic transfer learning approach pre-trained on 
generic EEG data, followed by parameter-efficient fine-tuning (using LoRA) of a modern Large Language 
Model (LLM). Furthermore, to bridge the gap between theoretical research and clinical usability, this 
project engineers an end-to-end, real-time inference architecture (via FastAPI and Next.js) capable of 
rendering decoded brainwaves with sub-second latency for edge-device deployment.

Introduction:
• The Context: Severe neuromotor diseases (like ALS or Locked-in Syndrome) strip patients of their 
ability to speak or write, though their cognitive functions remain intact.
• The Problem: While invasive BCIs (e.g., Neuralink, Utah Arrays) offer high fidelity, they require 
dangerous brain surgery. Non-invasive EEG caps are safe but produce highly noisy, continuous data 
streams that are exceptionally difficult for AI to translate into coherent sentences.
• The Proposed Solution: We are developing a software-only BCI system. By treating continuous 
brainwaves like a "foreign language," our AI model will map messy EEG signals into a finite "discrete 
codex" (a dictionary of brain states). These clean tokens are then fed into a highly optimized LLM to 
generate readable text in real-time.
• The Ultimate Goal: To deliver a deployable web-dashboard that a caregiver can use at a patient's 
bedside to read their translated thoughts in real-time, operating efficiently on standard consumer 
hardware.

Research Gaps:
Research Gap 1
The Generalization Gap: Current models (like DeWave) are highly sensitive to the specific subjects in the 
ZuCo dataset. They lack subject-agnostic transfer learning, meaning they perform poorly on new patients 
without extensive recalibration.
Research Gap 2
The Computational Overhead Gap: State-of-the-art models rely on older, heavyweight Seq2Seq 
architectures (like BART) and full-parameter fine-tuning. They are not optimized for parameter efficiency 
(PEFT/LoRA), making edge-deployment on consumer GPUs impossible.
Research Gap 3
The Clinical Usability Gap: Existing research operates entirely offline in Python scripts. There is currently 
no end-to-end framework capable of streaming live EEG data and rendering the translations in a real-time 
clinical dashboard.

Objectives:
• Objective 1 (Transfer Learning Pipeline): To develop a spatial-temporal EEG encoder pre-trained on 
generalized motor/imagery EEG datasets to improve cross-subject generalization.
• Objective 2 (Parameter-Efficient Model Optimization): To integrate a modern, quantized Large 
Language Model (e.g., LLaMA-3/Phi-3) using Low-Rank Adaptation (LoRA) to process discrete brain
state tokens under an 8GB VRAM constraint.
• Objective 3 (Real-Time Inference Architecture): To engineer a continuous-streaming microservice 
(FastAPI) capable of decoding simulated live EEG arrays with sub-second latency.
• Objective 4 (Clinical UI/UX Development): To build a web-based dashboard (Next.js) that visualizes 
the incoming brain waveform alongside the real-time translated text output for caregiver use.


