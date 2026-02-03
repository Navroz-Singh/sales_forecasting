### 1. `src/data_preprocessing.py`
**Purpose:** This file transforms raw transactional data into a structured, continuous-time format.

*   **`load_and_preprocess(csv_path)`**: The main pipeline.
    *   `df.columns = [c.lower() for c in df.columns]`: Normalizes column names (e.g., "Weekly_Sales" becomes "weekly_sales") to prevent case-sensitive errors.
    *   `df.groupby(['store', 'date']).agg(...)`: If the raw data has multiple entries for one day (e.g., sales per department), this aggregates them into a single total per store per day.
*   **The Store-Level Loop (`for store_id, group in df.groupby('store')`):**
    *   **Irregular Interval Handling:**
        *   `pd.date_range(...)`: This creates a perfect calendar of every Friday (Walmart's reporting day) between the start and end dates.
        *   `.reindex(full_range)`: This is crucial. If a store was closed for two weeks and has no data, this line inserts those dates back into the dataframe as empty (NaN) rows. This forces the model to acknowledge "missing" time.
    *   **Imputation (Filling Gaps):**
        *   `.ffill()`: Forward-fill. If Friday is missing, assume it’s the same as the previous Friday.
        *   `.interpolate(method='linear')`: For longer gaps, it draws a straight line between the last known sales and the next known sales.
*   **Feature Engineering:**
    *   **Continuous Time `t`**: `(timestamp - t_min) / (t_max - t_min)`. This normalizes time between 0 and 1. In Neural Laplace models, $t$ is the input variable for the differential equations.
    *   **Lag-Based Features (`ma_4`, `ema`)**: 
        *   `ma_4`: Moving Average of the last 4 weeks. It smooths out noise.
        *   `ema`: Exponential Moving Average. It gives more weight to *recent* sales, capturing momentum.
*   **Normalization (`MinMaxScaler`)**: 
    *   Neural networks struggle with large numbers (like \$1,000,000 sales). This squashes values between 0 and 1, ensuring the gradients don't "explode" during training.

---

### 2. `src/dataset.py`
**Purpose:** This converts the processed DataFrames into PyTorch **Tensors** and creates "Sliding Windows" for the model to look at.

*   **`__init__` (The Constructor):**
    *   **Split Ratios**: It divides the data (usually 70% Train, 15% Val, 15% Test). This ensures the model is tested on data it has never seen before.
    *   **The Sliding Window Loop**: 
        *   `range(len(data_slice) - seq_len - pred_len + 1)`: This iterates through the time series.
        *   `x = data_slice[i : i + seq_len]`: This takes 30 weeks of history (the "Lookback").
        *   `y = data_slice[i + seq_len : i + seq_len + pred_len, 0]`: This takes the *next* several weeks as the "Target" (what we want to predict).
        *   `t_target`: It specifically grabs the timestamps for the future weeks. The model needs to know *exactly* what time points it is predicting for.
*   **`__getitem__(self, idx)`**: 
    *   This is called by the PyTorch DataLoader. 
    *   It converts the selected window from a NumPy array into a `torch.tensor` with `float32` precision. It returns a triplet: `(History, Target_Sales, Target_Times)`.

---

### 3. `src/model.py`
**Purpose:** This is the "Brain" of the project. It connects the Transformer (Temporal logic) to the Laplace logic (Frequency logic).

*   **`__init__` (Architecture Setup):**
    *   `self.encoder (TimeAwareTransformer)`: Its job is to look at the 30-week history and compress it into a single "Context Vector."
    *   `self.to_latent`: A Linear layer that "distills" the Transformer output into a fixed-size latent representation $\mathbf{z}$ (the hidden state of the system).
    *   `self.laplace_rep (LaplaceRepresentation)`: A complex-valued network that maps $\mathbf{z}$ and frequency $s$ to the $s$-domain value $F(s)$.
*   **`forward(x, t_target)` (The Execution Path):**
    1.  **Temporal Encoding**: `x` (history) goes into the Transformer. The Transformer uses self-attention to decide which historical weeks are most important (e.g., "last year's Christmas is more important for this prediction than last week's random Tuesday").
    2.  **Latent Extraction**: `enc_out[:, -1, :]` takes the very last hidden state of the Transformer. This vector now contains a "summary" of the entire 30-week history.
    3.  **Generating S-Points**: 
        *   `get_laplace_param_points`: The Laplace transform requires us to evaluate the function at many complex points $s = \sigma + i\omega$. 
        *   This function creates a grid of these points (usually 33 points) in the complex plane.
    4.  **Frequency Prediction**: 
        *   `F_s = self.laplace_rep(s_points, z)`: The model predicts what the sales look like in the **Frequency Domain**. Instead of predicting "Dollars," it is predicting "Vibrations/Frequencies" of sales.
    5.  **The Inverse Laplace Transform (ILT)**:
        *   `inverse_laplace_transform(...)`: This is the math engine. It takes the frequencies ($F_s$) and the future time points ($t_{target}$) and performs a **Riemann Sum** (a complex integral).
        *   This "unrolls" the frequencies back into a time-series curve.
        *   **Crucial Benefit:** Because it uses an integral, the output is a **continuous function**. You can ask the model for the sales at week 1.5 or week 2.7, and it will give you a point on that smooth curve.

### Summary of the Workflow:
1.  **Pre-processing** cleans the mess and makes time a number ($0 \to 1$).
2.  **Dataset** creates a "Moving Window" of 30 weeks history and 8 weeks future.
3.  **Model** "reads" the history with a Transformer, converts it into a "Frequency Map" in the Laplace domain, and then "reconstructs" that map into a prediction curve using an Inverse Laplace Integral.


---

### 1. `src/modules/laplace_utils.py`
**Purpose:** This is the mathematical "engine room." It contains the algorithms for generating complex frequency points and performing the **Inverse Laplace Transform (ILT)**.

*   **`get_laplace_param_points(...)`**:
    *   **The Concept:** To perform an integral in the Laplace domain, we need to sample the function at specific "coordinates" in the complex plane. 
    *   `sigma = 2.5`: This is the real part of the complex number $s = \sigma + i\omega$. In Laplace theory, $\sigma$ acts as a "smoothing" or "decay" factor. It ensures the integral converges and doesn't explode.
    *   `omega = torch.linspace(...)`: This generates the imaginary parts (frequencies). We create a range of frequencies from negative to positive `max_freq`.
    *   `torch.complex(...)`: Combines the fixed $\sigma$ and the varying $\omega$ into a vector of complex numbers.
    *   `.expand(batch_size, time_points.size(1), n_terms)`: This broadcasts the coordinates so that every single prediction point in your batch has its own grid of 33 complex points to use for calculation.

*   **`inverse_laplace_transform(...)`**:
    *   **The Equation:** This implements the Bromwich Integral approximation: $f(t) \approx \frac{1}{2\pi} \int F(s)e^{st} ds$.
    *   `d_omega`: The "step size" between our frequency samples. In calculus, this is the $dx$ of your integral.
    *   `integrand = F_s * torch.exp(s * t)`: This is the core of the transform. It multiplies the model's predicted frequency ($F_s$) by the complex growth factor ($e^{st}$).
    *   `torch.sum(..., dim=-1) * d_omega`: This is the **Riemann Sum**. It adds up all the small pieces of the "integrand" across all frequencies to calculate the total area under the curve.
    *   `torch.real(...)`: Since physical sales cannot be "complex" (imaginary), we extract the real part of the result. The imaginary parts cancel each other out if the model is trained correctly.

---

### 2. `src/modules/laplace_components.py`
**Purpose:** Standard Neural Network layers (like `nn.Linear`) cannot handle complex numbers ($a + bi$). This file builds custom layers that can.

*   **`ComplexLinear` Class**:
    *   **The Problem:** If you multiply two complex numbers $(a+bi) \times (c+di)$, the result is $(ac - bd) + i(ad + bc)$. A standard linear layer doesn't know this rule.
    *   `self.fc_re` and `self.fc_im`: We create two separate real-valued linear layers to represent the Real and Imaginary parts of the weights.
    *   `out_re = self.fc_re(real) - self.fc_im(imag)`: Implements the $ac - bd$ part of the complex multiplication.
    *   `out_im = self.fc_re(imag) + self.fc_im(real)`: Implements the $ad + bc$ part.
    *   **Why?** This allows the network to learn phase shifts and oscillations (cycles) in the sales data.

*   **`LaplaceRepresentation` Class**:
    *   This is the network that actually learns the function $F(s)$.
    *   `context_mapper`: Takes the history summary ($z$) from the Transformer and turns it into a hidden state.
    *   `torch.cat([s_input, ctx], dim=-1)`: This is the "Conditioning" step. We tell the network: "Given the history of Store 3 ($ctx$) and this specific frequency ($s$), what is the magnitude of the signal?"
    *   `complex_mlp`: A stack of `ComplexLinear` layers with `nn.Tanh` activations. It outputs a single complex number $F(s)$ for every frequency point.

---

### 3. `src/modules/time_aware_transformer.py`
**Purpose:** This is the "Encoder." It reads the 30-week history and uses **Attention** to understand the patterns.

*   **`__init__`**:
    *   `input_proj`: Projects the 7 raw features (sales, holiday, etc.) into a higher-dimensional space (128 dimensions).
    *   `time_proj`: This is a "Temporal Embedding." It turns the scalar time value $t$ into a 128-dimensional vector.
    *   `nn.TransformerEncoderLayer`: A standard Transformer block that performs **Multi-Head Self-Attention**.

*   **`forward(src, t_emb)`**:
    *   `x = self.input_proj(src)`: Turns the history data into "embeddings."
    *   `t = self.time_proj(t_emb)`: Turns the timestamps into "time-embeddings."
    *   `x = x + t`: This is the **Time-Aware integration**. By adding the time-embedding to the feature-embedding, the model knows not just *what* happened, but *exactly when* it happened in the continuous timeline.
    *   `self.transformer_encoder(x)`: The attention mechanism kicks in. It compares every week in the 30-week history to every other week.
    *   **The Result:** It produces a "contextualized" version of the history where important weeks (like a promotion week) have higher "weight" in the final vector.

---

### How they work together (The Flow):
1.  **`TimeAwareTransformer`** reads the history and says: *"This store has a 4-week cycle and a big spike on holidays."* It outputs vector $z$.
2.  **`laplace_utils.get_laplace_param_points`** creates a grid of frequencies $s$.
3.  **`LaplaceRepresentation`** takes $z$ and $s$, using **`ComplexLinear`** layers to calculate $F(s)$. It says: *"If the history is $z$, the frequency response at $s$ should be this complex value."*
4.  **`laplace_utils.inverse_laplace_transform`** takes all those $F(s)$ values and "integrates" them back into the real world to give you the final sales prediction in dollars.

---

### 1. `train.py`
**Purpose:** This script manages the iterative learning process. It feeds data into the model, calculates the error, and adjusts the weights using calculus (backpropagation).

*   **`train()` (The Main Function)**:
    *   `torch.manual_seed(42)`: Ensures that the random initialization of weights is the same every time you run the script, making your experiments reproducible.
    *   **Data Loading**: 
        *   `train_loader` / `val_loader`: These use `DataLoader` to split the dataset into "Batches" (e.g., 64 samples at a time). This prevents the GPU memory from overflowing.
    *   **Optimization Setup**:
        *   `optim.Adam(...)`: The optimizer. It uses the "Adaptive Moment Estimation" algorithm to decide how much to change the weights based on the gradient.
        *   `scheduler.step()`: This gradually lowers the learning rate as training progresses. Think of it as "fine-tuning" the model as it gets closer to the solution.
*   **The Training Loop (`for epoch in range(cfg.EPOCHS)`)**:
    *   `model.train()`: Puts the model in "Training Mode" (enables Dropout and Batch Normalization).
    *   `preds = model(x, t_target)`: The **Forward Pass**. The model looks at 30 weeks and predicts 8.
    *   `loss = mse_criterion(preds, y)`: The **Objective Function**. It measures the Mean Squared Error (the distance) between the predicted curve and the actual ground truth.
    *   `loss.backward()`: The **Backward Pass**. PyTorch calculates the partial derivative of the loss with respect to every single weight in the network.
    *   **Gradient Clipping (`clip_grad_norm_`)**: 
        *   *Crucial Line:* `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`. 
        *   *Why?* Because Laplace transforms involve $e^{st}$ (complex exponentials), the gradients can become extremely large ("Exploding Gradients"). This line caps them at 1.0 to keep training stable.
*   **Validation & Checkpointing**:
    *   `model.eval()`: Puts the model in "Evaluation Mode" (freezes weights and disables dropout).
    *   `save_checkpoint(...)`: If the current model has a lower validation loss than the previous best, it saves the weights to `best_model.pth`.

---

### 2. `predict.py`
**Purpose:** This is the CLI (Command Line Interface) tool. It is used to generate a forecast for a specific store after the model is already trained.

*   **`predict(store_id, weeks)`**:
    *   **Context Retrieval**: It loads the full CSV just to get the *last 30 weeks* of data for the specific `store_id`. This serves as the "starting point" for the model.
    *   **Future Time Projection**:
        *   `avg_step = (max_t - min_t) / count`: It calculates the typical time distance between historical records.
        *   `future_t = [last_t + (i+1)*avg_step...]`: It builds a timeline of the "unseen future." Because LaplaceSalesNet is continuous, we could technically predict for any $t$, but we project based on the standard weekly cadence.
    *   **Model Loading**:
        *   `load_checkpoint(...)`: Pulls the "best" learned weights from the disk and injects them into the `LaplaceSalesNet` architecture.
    *   **Inference**:
        *   `with torch.no_grad()`: Tells PyTorch not to build a computational graph. This saves memory and makes the prediction faster because we don't need to calculate gradients for "backwards" updates.
        *   `preds_norm = model(x, t_target)`: Executes the Transformer -> Laplace -> ILT pipeline.
*   **Inverse Scaling**:
    *   `scaler.inverse_transform(...)`: The model predicts values between 0 and 1. This function maps them back to the original dollar amounts (e.g., converting 0.45 back into \$450,000).
*   **The `argparse` Block**:
    *   This allows you to run the script from your terminal using commands like: 
        `python predict.py --store_id 5 --weeks 12`

---

### How the Full System Operates Together:
1.  **`data_preprocessing`** cleans the Walmart data.
2.  **`train.py`** takes that data, uses the **`dataset`** to create windows, and trains the **`model`** (using the **`modules`**).
3.  The **`model`** uses the **`TimeAwareTransformer`** to understand the history and the **`LaplaceRepresentation`** + **`laplace_utils`** to generate a continuous prediction curve.
4.  **`predict.py`** (or **`app.py`**) loads the trained weights and uses them to project the sales of a specific store into the future.
5.  **`app.py`** provides the UI to visualize this entire process, showing the "Historical" blue line and the "Laplace Forecast" orange line.