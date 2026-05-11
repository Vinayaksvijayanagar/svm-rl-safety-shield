<div align="center">

# 🛡️ SVM RL Safety Shield

### SVM-based External Safety Layer for Reinforcement Learning Agents

<img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python">
<img src="https://img.shields.io/badge/RL-Safety-green?style=for-the-badge">
<img src="https://img.shields.io/badge/Scikit--Learn-SVM-orange?style=for-the-badge&logo=scikitlearn">
<img src="https://img.shields.io/badge/Status-Research-red?style=for-the-badge">

<br>

A lightweight plug-and-play safety interceptor that filters unsafe actions  
before they reach the environment.

---

</div>

## 🚀 Overview

This project introduces an **external SVM-based safety shield** that sits between any RL agent and the environment.

```text
RL Agent → SVM Shield → Environment
```

The shield intercepts dangerous actions before execution and can:

- ✅ Allow safe actions
- ❌ Block unsafe actions
- ⚠️ Apply soft penalties based on decision boundary distance

Unlike traditional Safe RL approaches, this method:

- Works with ANY RL algorithm
- Requires no formal safety specifications
- Supports nonlinear safety boundaries
- Uses One-Class SVM cold-start learning
- Supports online retraining

---

## ✨ Features

- 🔒 External action filtering
- 🧠 One-Class SVM bootstrap
- 📈 Online incremental retraining
- ⚡ Soft safety penalties
- 🧩 Plug-and-play architecture
- 🎯 Gym/Gymnasium wrapper support
- 🤖 Compatible with PPO, SAC, DQN, TD3, A2C

---

## 📂 Project Structure

```bash
svm-rl-safety-shield/
│
├── svm_rl_safety_shield.py
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/your-username/svm-rl-safety-shield.git
cd svm-rl-safety-shield
```

### Install Dependencies

```bash
pip install numpy scikit-learn gymnasium
```

---

## ▶️ Run Demo

```bash
python svm_rl_safety_shield.py
```

---

## 🧪 Example Output

```text
=======================================================
SVM Safety Shield for RL — Demo
=======================================================

[SVMShield] One-Class SVM bootstrapped on 300 safe samples.
[SVMShield] Retrained on 400 samples (350 safe, 50 unsafe)

[Test] Filtering actions...

Safe state (near center)  → PASSED
Danger state              → BLOCKED
Borderline state          → BLOCKED

[Done] Shield working correctly.
```

---

## 🧠 Core Concept

The shield learns:

```text
(state, action) → Safe / Unsafe
```

using SVM classification.

Unsafe actions are:
- blocked
- replaced with fallback actions
- penalized using decision distance

---

## 🏗️ Architecture

```text
┌─────────────┐
│ RL Agent    │
└──────┬──────┘
       │ Proposed Action
       ▼
┌─────────────┐
│ SVM Shield  │
└──────┬──────┘
       │ Safe Action
       ▼
┌─────────────┐
│ Environment │
└─────────────┘
```

---

## 📚 Tech Stack

| Technology | Usage |
|------------|-------|
| Python | Core Development |
| NumPy | Numerical Operations |
| Scikit-learn | SVM Models |
| Gym/Gymnasium | RL Environment |

---

## 🔮 Future Improvements

- Deep Kernel Learning
- GPU Acceleration
- Adaptive Safety Thresholds
- Multi-Agent Safety
- Robotics Integration
- Continuous Action Optimization

---

## 📖 Research Motivation

Most safe RL systems:
- depend on constrained MDPs
- require formal verification
- are tightly coupled to specific RL algorithms

This project explores a lightweight external safety interceptor that generalizes across RL methods.

---

## 👨‍💻 Author

**Vinayak Vijayanagar**

- GitHub: https://github.com/your-username
- LinkedIn: https://linkedin.com/in/your-profile

---

## ⭐ Support

If you found this project useful:

🌟 Star the repository  
🍴 Fork the project  
🧠 Explore safe reinforcement learning research

---

## 📜 License

MIT License
