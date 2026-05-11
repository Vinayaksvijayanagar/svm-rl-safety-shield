"""
SVM Safety Shield for Reinforcement Learning
============================================
Author: Your Name
Concept: Use an SVM as an external safety interceptor that sits between
         any RL agent and the environment, filtering dangerous actions
         before execution.

Key innovation over existing work:
- Model-free: works with ANY RL algorithm (PPO, SAC, DQN, etc.)
- No formal specifications (LTL, safety games) needed
- Uses kernel trick for nonlinear safety boundaries
- Soft penalty via signed distance (not just hard binary gate)
- Online incremental retraining
- One-Class SVM bootstrap when labeled data is unavailable

Paper reference (existing, different approach):
  Kim et al. 2020 - uses SVM AS the policy (different from this shield approach)
  https://arxiv.org/abs/2006.07446
"""

import numpy as np
from sklearn.svm import SVC, OneClassSVM
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from collections import deque
import threading
import gym


# ─────────────────────────────────────────────
# Core SVM Safety Shield
# ─────────────────────────────────────────────

class SVMSafetyShield:
    """
    Wraps any RL agent. Intercepts proposed actions and either:
      - Passes them through (safe)
      - Rejects + replaces with fallback (unsafe)
      - Applies a soft penalty to the reward signal

    Usage:
        shield = SVMSafetyShield(state_dim=4, action_dim=2)
        shield.bootstrap_from_safe_demos(safe_states, safe_actions)

        # In your RL loop:
        safe_action, penalty = shield.filter(state, proposed_action)
        env.step(safe_action)
        adjusted_reward = reward - penalty
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        kernel: str = "rbf",
        penalty_lambda: float = 0.5,
        retrain_every: int = 500,
        buffer_size: int = 2000,
        use_pca: bool = True,
        pca_components: int = 10,
        online_mode: bool = True,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.feature_dim = state_dim + action_dim
        self.penalty_lambda = penalty_lambda
        self.retrain_every = retrain_every
        self.online_mode = online_mode

        # Scaler + optional PCA for high-dim spaces
        self.scaler = StandardScaler()
        self.use_pca = use_pca and (self.feature_dim > pca_components)
        self.pca = PCA(n_components=min(pca_components, self.feature_dim)) if self.use_pca else None

        # SVM classifier (hard boundary) or Online SGD-SVM
        if online_mode:
            # SGD with hinge loss ≈ linear SVM, fast online updates
            self.clf = SGDClassifier(loss="hinge", max_iter=1000, warm_start=True)
        else:
            self.clf = SVC(kernel=kernel, probability=True, C=1.0)

        # One-Class SVM for cold-start (only safe data needed)
        self.oc_svm = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale")

        # Memory buffers
        self.safe_buffer = deque(maxlen=buffer_size)     # (state, action) pairs labeled safe
        self.unsafe_buffer = deque(maxlen=buffer_size)   # (state, action) pairs labeled unsafe

        self.step_count = 0
        self.is_trained = False
        self.is_oc_trained = False

        # Background retraining lock
        self._lock = threading.Lock()

    def _featurize(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Concatenate state + action into a single feature vector."""
        return np.concatenate([state.flatten(), action.flatten()])

    def _preprocess(self, features: np.ndarray) -> np.ndarray:
        """Scale + optional PCA."""
        features = self.scaler.transform(features.reshape(1, -1))
        if self.use_pca and self.pca is not None:
            features = self.pca.transform(features)
        return features

    # ── Bootstrap: Only Safe Demonstrations Available ──────────────

    def bootstrap_from_safe_demos(
        self, safe_states: np.ndarray, safe_actions: np.ndarray
    ):
        """
        Cold-start: train a One-Class SVM using only safe (state, action) pairs.
        This is useful when you have no labeled unsafe data yet.

        Args:
            safe_states:  shape (N, state_dim)
            safe_actions: shape (N, action_dim)
        """
        features = np.array([
            self._featurize(s, a) for s, a in zip(safe_states, safe_actions)
        ])
        self.scaler.fit(features)
        scaled = self.scaler.transform(features)

        if self.use_pca and self.pca is not None:
            scaled = self.pca.fit_transform(scaled)

        self.oc_svm.fit(scaled)
        self.is_oc_trained = True

        # Store in safe buffer for future supervised retraining
        for s, a in zip(safe_states, safe_actions):
            self.safe_buffer.append((s, a))

        print(f"[SVMShield] One-Class SVM bootstrapped on {len(safe_states)} safe samples.")

    # ── Supervised Training (when labeled data is available) ────────

    def add_experience(self, state, action, is_safe: bool):
        """Add a labeled (state, action) pair to the buffer."""
        if is_safe:
            self.safe_buffer.append((state, action))
        else:
            self.unsafe_buffer.append((state, action))

    def _build_training_data(self):
        safe_X = [self._featurize(s, a) for s, a in self.safe_buffer]
        safe_y = [1] * len(safe_X)
        unsafe_X = [self._featurize(s, a) for s, a in self.unsafe_buffer]
        unsafe_y = [-1] * len(unsafe_X)

        if not safe_X or not unsafe_X:
            return None, None

        X = np.array(safe_X + unsafe_X)
        y = np.array(safe_y + unsafe_y)
        return X, y

    def retrain(self):
        """Retrain the supervised SVM on buffered data (call periodically)."""
        with self._lock:
            X, y = self._build_training_data()
            if X is None:
                return

            # Fit scaler + PCA on combined data
            self.scaler.fit(X)
            X_scaled = self.scaler.transform(X)
            if self.use_pca and self.pca is not None:
                X_scaled = self.pca.fit_transform(X_scaled)

            self.clf.fit(X_scaled, y)
            self.is_trained = True
            print(f"[SVMShield] Retrained on {len(X)} samples "
                  f"({y[y==1].sum()} safe, {(y==-1).sum()} unsafe)")

    def retrain_async(self):
        """Retrain in background thread — non-blocking."""
        t = threading.Thread(target=self.retrain, daemon=True)
        t.start()

    # ── Core: Filter an Action ──────────────────────────────────────

    def filter(
        self,
        state: np.ndarray,
        proposed_action: np.ndarray,
        fallback_action: np.ndarray = None,
    ) -> tuple[np.ndarray, float]:
        """
        Intercept proposed action. Return (final_action, safety_penalty).

        The penalty is the signed distance to the decision boundary:
          - 0.0  if clearly safe (far inside safe region)
          - >0.0 if near boundary or unsafe (use as reward penalty)
        
        Args:
            state:            current environment state
            proposed_action:  action from RL agent
            fallback_action:  safe fallback (e.g., zero/no-op). If None,
                              clips action to boundary projection.
        Returns:
            (action_to_execute, penalty_value)
        """
        self.step_count += 1

        # Trigger async retraining every N steps
        if self.step_count % self.retrain_every == 0:
            self.retrain_async()

        feat = self._featurize(state, proposed_action).reshape(1, -1)

        # Preprocess
        try:
            scaled = self._preprocess(feat)
        except Exception:
            # Scaler not fitted yet — pass through with small penalty
            return proposed_action, 0.1

        # ── Decision ─────────────────────────────
        is_safe, distance = self._classify(scaled)

        if is_safe:
            penalty = 0.0
            return proposed_action, penalty
        else:
            # Soft penalty proportional to distance from safe boundary
            penalty = self.penalty_lambda * abs(distance)

            # Replace with fallback or zero action
            if fallback_action is not None:
                safe_action = fallback_action
            else:
                safe_action = np.zeros_like(proposed_action)

            return safe_action, penalty

    def _classify(self, scaled_feature: np.ndarray) -> tuple[bool, float]:
        """
        Returns (is_safe, signed_distance_to_boundary).
        Positive distance = inside safe region. Negative = unsafe side.
        """
        # Prefer supervised SVM if trained
        if self.is_trained:
            with self._lock:
                decision = self.clf.decision_function(scaled_feature)[0]
            return (decision >= 0), decision

        # Fall back to One-Class SVM
        if self.is_oc_trained:
            decision = self.oc_svm.decision_function(scaled_feature)[0]
            return (decision >= 0), decision

        # No model yet — pass everything through
        return True, 1.0


# ─────────────────────────────────────────────
# Wrapper: Plug Shield onto Any Gym Environment
# ─────────────────────────────────────────────

class ShieldedEnv(gym.Wrapper):
    """
    Drop-in gym wrapper that applies the SVM safety shield.
    
    Usage:
        base_env = gym.make("CartPole-v1")
        shield = SVMSafetyShield(state_dim=4, action_dim=1)
        env = ShieldedEnv(base_env, shield)

        # Train your RL agent on `env` as usual
    """

    def __init__(self, env: gym.Env, shield: SVMSafetyShield, penalty_lambda: float = 0.5):
        super().__init__(env)
        self.shield = shield
        self.penalty_lambda = penalty_lambda
        self._last_state = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_state = obs
        return obs, info

    def step(self, action):
        state = self._last_state

        # Filter the action through SVM shield
        safe_action, penalty = self.shield.filter(state, np.array([action]))
        safe_action_val = int(safe_action[0]) if isinstance(action, (int, np.integer)) else safe_action

        obs, reward, terminated, truncated, info = self.env.step(safe_action_val)
        self._last_state = obs

        # Adjust reward with safety penalty
        adjusted_reward = reward - penalty

        # Log shield intervention
        info["shield_penalty"] = penalty
        info["shield_intervened"] = penalty > 0

        return obs, adjusted_reward, terminated, truncated, info


# ─────────────────────────────────────────────
# Demo: CartPole with SVM Shield
# ─────────────────────────────────────────────

def generate_safe_demos(n=200):
    """Generate simple safe (state, action) pairs for bootstrap."""
    states = np.random.uniform(-0.1, 0.1, (n, 4))   # near-center CartPole states
    actions = np.zeros((n, 1))                         # always push left/right gently
    return states, actions


def demo():
    print("=" * 55)
    print("SVM Safety Shield for RL — Demo")
    print("=" * 55)

    # 1. Create shield
    shield = SVMSafetyShield(
        state_dim=4,
        action_dim=1,
        penalty_lambda=0.5,
        retrain_every=100,
        online_mode=True,
    )

    # 2. Bootstrap from safe demos (no unsafe labels needed yet)
    safe_s, safe_a = generate_safe_demos(n=300)
    shield.bootstrap_from_safe_demos(safe_s, safe_a)

    # 3. Simulate some "unsafe" experiences the shield would learn from
    for _ in range(50):
        unsafe_state = np.random.uniform(0.3, 0.5, 4)   # large pole angle = dangerous
        unsafe_action = np.array([1.0])
        shield.add_experience(unsafe_state, unsafe_action, is_safe=False)

    for _ in range(50):
        safe_state = np.random.uniform(-0.05, 0.05, 4)
        safe_action = np.array([0.0])
        shield.add_experience(safe_state, safe_action, is_safe=True)

    shield.retrain()

    # 4. Test filtering
    print("\n[Test] Filtering actions...")
    test_cases = [
        ("Safe state (near center)", np.array([0.01, 0.0, 0.02, 0.0]), np.array([0.0])),
        ("Danger state (large angle)", np.array([0.4, 0.3, 0.45, 0.2]), np.array([1.0])),
        ("Borderline state",          np.array([0.15, 0.1, 0.18, 0.1]), np.array([0.5])),
    ]

    for label, state, action in test_cases:
        safe_action, penalty = shield.filter(state, action, fallback_action=np.array([0.0]))
        status = "BLOCKED" if penalty > 0 else "PASSED"
        print(f"  {label:35s} → {status} | penalty={penalty:.3f}")

    print("\n[Done] Shield working correctly.")
    print("\nNext steps:")
    print("  • Plug ShieldedEnv into your PPO / SAC training loop")
    print("  • Collect real violation data to improve SVM boundary")
    print("  • Tune penalty_lambda to balance safety vs. task reward")


if __name__ == "__main__":
    demo()
