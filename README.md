# SafetyLens

**A privacy-first edge action-recognition pipeline: inference optimization, quantization, and real-time communication**

![Overview: p(fire) curves of a well-detected clip and a missed clip](./assets/fig0_curves.png)  

**Key results** (device: Jetson Orin Nano Super, model: MoViNet-A0)
- **Runtime.** At the same FP16, TensorRT has a 2.76× shorter mean latency than ONNX Runtime (22.86 → 8.27 ms) and about 4.0× less energy per inference (124.2 → 31.1 mJ). All six cells (two runtimes × three precisions) were measured, and TensorRT FP16 had the lowest latency and energy (Section 5.3).
- **Quantization.** On this device, this model, and these clips, TensorRT INT8 (MinMax static PTQ) was slower than TensorRT FP16 (12.95 vs 8.27 ms) and not faster than TensorRT FP32 (12.31 ms). Only 1 of 30 clips matched the FP32 top-1, and in every clip the maximum INT8 logit was tied across several classes (Section 5.4). The cause was not identified and is left to the follow-up plan.
- **Detection.** In the final evaluation (stand lamp lighting, 20 fire clips + 10 control clips, detection rule $\theta=0.07$, $N=2$ fixed before evaluation), recall was 18/20 for ONNX FP32, 18/20 for TensorRT FP16, and 0/20 for TensorRT INT8. All three engines had 0/10 false detections on the controls and 0 events in 40.3 minutes of fire-free long video (95% upper bound about 4.5 per hour). The INT8 zeros come from probabilities being pushed close to 0 for every input and are not a benefit.
- **Communication.** In six outage trials, the number of duplicate events stored on the server was 0. Every lost event was one the edge buffer limit (10 events) pushed out, oldest first (D300: 1, D300p: 1, D600: 12).
- **Privacy.** For the same 6-second event, only a skeleton of about 33–60 KB is sent instead of an original clip of about 0.78–0.86 MB (Section 5.6). A skeleton is not anonymous (Section 2.2).
- **Live.** In 5 live-camera runs, 3 events fired and all were stored on the server (detection-time p of 0.10–0.54). Two runs produced no event, and the response differed from run to run for the same lighter motion (Section 5.6).

---

## 1. Overview (8)

### 1.1 Abstract

A system that processes video obtains personal information the moment it films a person. This project makes the decision on an edge device (Jetson Orin Nano) next to the camera and sends only joint coordinates (a skeleton) and metadata out of the device. The same model (MoViNet-A0) is measured in the same way in six combinations of ONNX Runtime and TensorRT with FP32, FP16, and INT8, comparing speed, power, energy, and output agreement, and recording what quantization saves and what it loses. On this device and these clips, TensorRT FP16 had the lowest latency (8.27 ms) and energy (31.1 mJ), TensorRT INT8 (MinMax static PTQ) was not even faster than TensorRT FP32, and it **detected 0 of 20 fire clips that I filmed myself (FP16 detected 18)**. The cause was not identified and is left to the follow-up plan. Detection and server storage are connected by MQTT; I try a structure in which events survive a lost connection and describe the result. Whether the system runs end to end from camera input to server storage was checked with 5 short runs (Section 5.6). The monitored target is one class (`lighting fire`) chosen from the public labels; it is not a class trained for real hazardous behavior, and what is studied is not the class but the process *bad behavior → edge/server data handling → real-time inference*.

Information that is not collected cannot leak, so the original video is used and deleted inside the edge and only minimal information is sent out (collect less). To make the same decision with less computation and energy, I measure how much changing runtime and precision reduces them and at what cost (use less). These two ideas tie the whole project together.

### 1.2 Research questions

- **RQ1.** Can the information needed to confirm a behavior reach the server without sending the original video out of the device?
- **RQ2.** On the edge, how much do speed and power change with the deployment path (runtime, precision), and what does quantization save and lose relative to FP32?
- **RQ3.** Are events not lost even when the edge–server connection is cut?

RQ1 is covered in Sections 2 and 4, RQ2 in Section 5, and RQ3 in Section 4.

RQ2 is the center of this project. RQ1 (privacy) and RQ3 (outage) are supporting questions about conditions the system must satisfy. The detection performance in Section 5.5 corresponds to the RQ2 question "does real detection survive when runtime and precision are changed?".

<!-- Needs check (author): the connecting sentences above are a draft. The wording of the RQs was not changed. -->

### 1.3 Why `lighting fire`

It has a public label and can be filmed safely with a candle and a lighter. Data on hazardous behavior for public-safety purposes is hard to obtain directly because of ethics and safety, so I used the closest class among the public labels as the monitored behavior. Because I did not train the model myself, the filmed behavior is not exactly the same as the class behavior, so these results cannot be called the detection performance for real hazardous behavior. This limitation is written in Section 6.

### 1.4 Scope: device class and model

- **The model is fixed in its pretrained state.** MoViNet-A0 (Kinetics-600) is neither trained nor adjusted. Only the runtime and the number format change. Quantization-aware training (QAT), which compensates accuracy loss by training, requires retraining the model, so it is outside the scope of this project and left as future work.
- **The target device is a Jetson-class edge GPU.** The video model needed a CUDA-capable GPU, and another reason was to try TensorRT INT8 quantization directly on a Jetson, which TensorRT is tuned for. Putting this video model on sensor-sized chips or microcontroller (MCU)-class devices is not covered.

---

## 2. Privacy (10)

Privacy is the background that shaped this design, not an add-on feature.

### 2.1 Choice of representation

Let $X$ be the original video, $I$ a personal identifier, and $Z$ the representation sent to the server. Since $Z$ is computed from $X$ inside the device, the data processing inequality gives

$$I(Z;I)\ \le\ I(X;I)$$

Processing inside the device cannot increase identifying information, and which $Z$ we choose decides how much it is reduced.

A face blur is also a function of $X$, but body shape, color, clothing, and background remain. A skeleton keeps only joint coordinates.

![Representation the server receives: skeletons of fire (event df9a3d78) and idle (idle_207)](./assets/skeleton_f4_fire_vs_idle.gif)

An example of the representation the server receives. The left is a fire clip for which an event was sent (event `df9a3d78`, coordinates stored on the server) and the right is an idle clip for which no event was sent (`idle_207`, extracted offline); both show only the upper-body points caught inside the frame out of 33 joint points. There is no video, only joint coordinates, so no face or background remains. The clip on the right has a hand raised toward the face, but no event was produced.


### 2.2 A skeleton is not anonymous

A study estimated gender at about 87% and re-identification at about 80% from skeleton sequences (Moon et al., arXiv:2111.15129). So I do not claim $I(Z;I)=0$; I only write "reduced". Noise injection is future work.

### 2.3 Data lifetime

- Camera frames: edge memory, only during inference
- Saved clips (only on detection): on the edge; deleted by default 10 minutes after the acknowledgment (ack), kept that long so there is room to resend if an ack is lost or wrong. The camera test in Section 5.6 ran with this reduced to 60 seconds.
- Skeleton + metadata: edge buffer → server; deleted from the buffer on ack; the server keeps only the latest 10 by default (the Section 5.6 test ran with the setting that does not delete)

Deletion is a file deletion (`unlink`), not a secure erase that overwrites the contents on the storage device. If the connection is cut for a long time there is no ack, so clips stay for that time too.

### 2.4 GDPR mapping

Storing only on detection corresponds to data minimization (Art. 5(1)(c)) and purpose limitation (Art. 5(1)(b)), deletion and the server-side count limit to storage limitation (Art. 5(1)(e)), and not sending the original to integrity and confidentiality (Art. 5(1)(f)). Building this structure from the start corresponds to data protection by design (Art. 25). It was applied in a personal experimental setting; deployment in public places is not covered.

---

## 3. System design (12)

### 3.1 Structure

```mermaid
%%{init: {"flowchart": {"rankSpacing": 25, "nodeSpacing": 30}}}%%
flowchart TB
    subgraph EDGE["Edge (Jetson Orin Nano): inference, skeleton, and sending next to the camera"]
        direction TB
        CAM["① Camera (or clip)"] --> DET["② MoViNet-A0 (GPU)<br/>p ≥ θ for N consecutive windows?"]
        DET -->|"detected"| POSE["③ MediaPipe Pose (CPU)<br/>skeleton extraction"]
        POSE --> BUF["④ Event + SQLite buffer<br/>(limit 10)"]
        BUF -.->|"10 min after ack"| DEL["Delete original clip"]
    end
    EDGE ==>|"⑤ MQTT QoS 1 publish ↔ ack"| SERVER
    subgraph SERVER["Local server (Mac / PC): receive, store, and display"]
        direction TB
        BRK["Mosquitto broker"] --> ING["⑥ Receive and store<br/>(SQLite / PostgreSQL)"] --> UI["⑦ Web UI<br/>(list, skeleton playback)"]
    end
```

The GPU handles only ②, and the CPU handles the rest. The edge keeps detecting without a server, and the server receives only events, with no access to the model, the video, or the camera.

### 3.2 Detection rule and edge pipeline

An event fires when the probability of the monitored behavior stays at or above a threshold $\theta$ for $N$ consecutive windows, and right after that a cooldown (30 s) prevents the same event from being made again. Raising $N$ reduces false detections from a single spike but delays detection by that much. A window is 2 seconds long and slides by 0.5 seconds, so windows overlap. $\theta$ and $N$ are set once from the output on calibration clips (Section 5.5), and the same values are used for all engines ($\theta=0.07$, $N=2$, Section 5.5. They were chosen with the calibration clips before evaluation and were not changed afterward). The monitored target is the single class `lighting fire`.

- Continuous recording is not done; a clip is saved only on detection.
- Metadata is recorded (time, confidence, backend, latency, length `duration_s`).
- On detection, the 4 seconds before and 2 seconds after that moment are saved as an mp4 (other frames exist only in memory and disappear). A skeleton is made from the saved clip with MediaPipe Pose. Only one person is recognized, with 33 joint points (x, y, z, visibility) per frame. It is extracted at 10 frames per second (default), and frames in which no person was caught are left out.
- By default, 10 minutes after the ack the original clip is deleted (`--keep-s`), and leftover originals are cleaned up at startup. A separate clip is saved and deleted for each event.

### 3.3 Components

- Action recognition: edge GPU, MoViNet-A0, TensorRT 10.3
- Rule, video processing, skeleton: edge CPU, MediaPipe Pose (one person)
- Offline buffer: edge, SQLite
- Real-time entry point: `edge_live.py` (ties camera input, detection rule, clip saving, skeleton, sending, and deletion into one flow)
- Transport: edge → server, MQTT (QoS 1)
- Server: local PC, Docker Compose (FastAPI backend + PostgreSQL + Mosquitto broker), Next.js UI (event list, detail, skeleton playback)

The web scaffolding of the server and UI (FastAPI, Next.js, Docker Compose) is taken from an earlier project (AgriSight), adapted to SafetyLens, with MQTT reception and the skeleton view added. It is not an object of experiment in this project.

**Relation between the communication tests and the server implementations.** The outage tests in Section 4 were run with `communication/server_mqtt.py` (SQLite storage). `backend/mqtt_ingest.py` (PostgreSQL storage) is a separate implementation of the same MQTT and ack protocol, and no outage test was run on it.

### 3.4 Demonstration

![Skeleton received by the server (event df9a3d78, 60 frames)](./assets/skeleton_df9a3d78_server_received.gif)

Drawn only from the coordinates stored on the server (event `df9a3d78`, 10 fps, 60 frames, 6 seconds). Joint coordinates were drawn, not video, and points with visibility below 0.5 or outside the frame were not drawn. It was not played in the web UI. The web UI is a prototype built with mock data and is not connected to live reception (Section 3.3).

> **[Figure slot F6]** Demo GIF: record the edge terminal log and the server screen on one screen (detection → server reflection).
> **[Figure slot F7]** Recovery GIF: the scene where events follow after reconnection following an outage.

---

## 4. Communication (15)

### 4.1 MQTT configuration

Topics are `safetylens/<device>/events`, `ack`, and `status`. Events are sent with QoS 1, and after storing an event the server returns an application-level acknowledgment (ack: stored, duplicate, rejected). The edge does not delete from the buffer before receiving an ack. QoS 1 is the level that resends until a receipt arrives, which prevents loss but allows duplicates. Because the server can filter duplicates, I chose to prevent loss (QoS 0 can lose messages, and QoS 2 has a long procedure). The server filters duplicates by `event_id`, turning *at-least-once* delivery into *effectively-once* processing. Connection state is announced with the LWT (last will message). The edge resends the same event if no ack arrives within 5 seconds.

### 4.2 Outage and buffer

Let the outage duration be $T_{\text{out}}$, the event rate $\lambda_e$, and the size of one event $\bar S$; the buffer must hold at least

$$M\ \ge\ \lambda_e\,T_{\text{out}}\,\bar S$$

The limit is 10 events, and when exceeded the oldest are deleted. Events have a cooldown (30 s: long enough that one behavior is not split into several events, short enough that repeated behavior is not missed; tuned with pilot clips), so $\lambda_e\le 1/\text{cooldown}$, and the lower bound of the outage duration that 10 events can survive without loss is $10\times$cooldown (300 seconds for a 30-second cooldown); at real event rates it is longer. $\bar S$ is proportional to the number of skeleton frames (video length × frames per second) × 33 points × 4 values, and the per-event average is measured. After reconnection, events are sent oldest first.

### 4.3 Outage test results

**Method.** On one Mac I ran the server (`server_mqtt.py` + SQLite) and Docker Mosquitto 2.1.4, and the Jetson's `edge_mqtt.py` sent dummy events (`dummy_skeleton`) every 30 seconds. An outage was created by stopping and restarting the broker container (`docker stop` → wait → `docker start`). Each outage duration was tested once, and the buffer limit is 10 as a test setting. The broker settings during the tests were `listener 1883`, anonymous allowed, no persistence (only D300p had persistence on).

**Table.** D10 was run manually, so the target and actual offline times differ (Appendix B).

| Trial | Offline (s) | Generated | Stored on server | Dropped at edge | Resent | Duplicates | rtt median (ms) | e2e max (s) |
|---|---|---|---|---|---|---|---|---|
| D10 (manual, Appendix B) | 31.8 | 7 | 7 | 0 | 0 | 0 | 185.8 | 6.3 |
| D10b | 15.5 | 7 | 7 | 0 | 0 | 0 | 229.0 | 8.6 |
| D60 | 62.1 | 8 | 8 | 0 | 0 | 0 | 513.9 | 38.7 |
| D300 | 303.9 | 16 | 15 | 1 | 10 | 0 | 31,856 | 293.5 |
| D600 | 607.2 | 26 | 14 | 12 | 9 | 0 | 26,945 | 272.7 |
| D300p (persistence on) | 333.5 | 16 | 15 | 1 | 0 | 0 | 208.1 | 279.4 |

![Server receive times per outage test](./assets/fig8_outage_timeline.png)  

**How to read it.**
- In every trial, `loss = edge drops`. No event vanished in transit; the only losses were events the edge deleted, oldest first, after exceeding the buffer limit (10). With a 30-second cooldown, 10 events is about 300 seconds, so the results of D300 (1 dropped) and D600 (12 dropped) match the calculation in Section 4.2 (dropping starts at about 300 seconds).
- Duplicates were 0 in every trial, and the consistency check between the stored count and `event_id` passed everywhere (`consistent=OK`).
- **D300p (persistence on).** The broker log confirmed that persistence worked (DB saved at stop, "Restored 2 clients, 3 subscriptions, 1 client messages" at restart). But the 0 resends and the low rtt median of 208 ms **cannot be attributed to persistence**. In this trial the server reconnected before the edge (about 28 s vs 30 s), while in D300 the edge reconnected first (about 1 s) and the server was about 28 s late. The difference in delay also comes from this reconnection order. The protection of the broker queuing messages would have to be tested in the order "the edge connects first and the server is late", and that was not done.
- **Send time right after reconnection.** In D300p, the 10 events in the edge buffer went out 0.2 seconds after reconnection and were all acknowledged within about 0.6 seconds (all on the first attempt). By server receive time, the 10 events of D300p arrived within 0.37 s, D300 within about 2.3 s, and D600 also within about 2.3 s. The cause of the roughly 2-second gaps after the first event in D300 and D600 was not identified.
- The rtt (round trip to the ack) in D300 and D600 reflects the server's resubscription delay, not network latency. By the broker log, in D300 after the broker restarted, the edge reconnected in about 1 second and the server about 28 seconds later (the server's reconnection wait is up to 30 seconds). So the rtt of resent events shows tens of seconds. In D60 the server reconnected immediately, and in D10b the server reconnected after 5 seconds and the edge after 6, so there were 0 resends.

**Limitations.**
- Because the broker is stopped and started, the server-side connection is cut as well. It is not an outage of only the edge↔broker segment.
- One trial per condition, dummy events, 30-second interval. The edge network was weak, so broker "exceeded timeout" disconnects were mixed in (rtt 185–514 ms).
- The buffer limit of 10 is a test setting.
- Except for D300p, the test broker had persistence off, and the repository's `mosquitto.conf` has the same setting (the persistence line was removed). Because of the order issue above, D300p does not show the effect of persistence.
- `backend/mqtt_ingest.py` (PostgreSQL) was not tested (Section 3.3).

**RQ1 (information delivery).** For the same 6-second event, against an original clip (640×360 mp4) of 0.78–0.86 MB, the skeleton JSON actually sent was 33–60 KB, about 1/14 to 1/24 (Section 5.6). What can be confirmed on the server is the coordinates of the 33 body joint points and metadata (time, confidence, backend, latency, length); flames and candles are not visible. In other words, "a person moved like this at that time" reaches the server, but "what was lit" does not.

---

## 5. Experiments (50)

### 5.1 Target and measurement rules

**Target.** Jetson Orin Nano, MoViNet-A0 (pretrained on Kinetics-600), input $(1,3,8,172,172)$ = batch 1, 3 color channels, 8 frames, height 172, width 172 (one piece of video). The model is neither trained nor adjusted. Only the runtime and number format change.

**Comparison grid.** To avoid mixing the effect of the runtime (the software that actually runs the model: ONNX Runtime, TensorRT) with the effect of precision, only one is changed at a time.

- Same precision, only the runtime changes: ONNX FP16 vs TensorRT FP16 (same column)
- Same runtime, only the precision changes: TensorRT FP16 vs INT8, ONNX FP32 vs INT8 (same row). INT8 is compared only with the baseline of its own runtime. ONNX INT8 and TensorRT INT8 are not compared directly because their quantization implementations differ.
- PyTorch FP32 was not measured. All six cells (ONNX 3 + TensorRT 3) were measured.

**What was held fixed.** The same model file (with padding folded), the same input, the same input size, the same power mode and `jetson_clocks`, the same warm-up and repeats, and the same measurement code. Each TensorRT engine was built once with its hash and options recorded and never rebuilt (FP16 engine `b209d894153c`, INT8 engine `57ca2207bf87`, FP32 engine `ea8c3035af8f`; every TensorRT row of the measurement record `summary.csv` matches these hashes). Library versions are in the appendix. The power mode is 25 W (`nvpmodel`), and the measurement script (`run_benchmark.sh`) fixed the clocks at maximum with `jetson_clocks` and restored them afterward. The reason for fixing them is that with default settings the GPU and CPU clocks move up and down with load, making the latency of the same model fluctuate. In exchange, these results are values at maximum clocks, not at the usual clocks (Section 6).

**Measurement rules.** The reference is the MLPerf Inference single-stream rule (at least 1,000 runs and 60 seconds, percentile latency). Additional controls this project applied are separating profiling, building each engine once with its hash recorded, ABAB ordering, and temperature waiting. Differences from MLPerf are that power was measured only with the `tegrastats` board sensor without cross-checking against an external power meter, and that the quality criterion is agreement with the FP32 output rather than an accuracy target. A round is one repetition that measures every method once from the beginning.
- Input: 16 inputs made from real clips are cycled.
- Order: methods are alternated (ABAB order) over 3 rounds, with even rounds in reverse order. After 50 warm-up runs, each method is measured for at least 60 seconds. Before measuring, wait until the temperature falls to the post-idle Tj + 3 °C or lower (minimum 30 s, maximum 240 s).
- Latency: *NumPy → GPU copy → inference → CPU copy → NumPy*, copies included (host-to-host). Preprocessing is not included (same as MLPerf). I look at the mean, $p_{50}$ (median: half of the measurements are faster), $p_{90}$, $p_{95}$, $p_{99}$ (99% of the measurements are faster), and the maximum. The number after $p$ is a percentile and has nothing to do with accuracy. The tail is also summarized by $p_{99}/p_{50}$ and the coefficient of variation (cov, standard deviation ÷ mean).
- Profiling is separated from the runs that measure latency.
- Memory: from the whole-board RAM usage of `tegrastats`, (peak during measurement − value at start) is taken per round. Because CPU and GPU share memory and engine loading is included, it is not per-process usage but "how much more the whole board used when this method was loaded".
- Quality: agreement with the FP32 output (top-1, logit difference, $p(\text{fire})$ difference) is reported against the reference. Since "agreement" between the same backend is meaningless, the reference is always ONNX FP32.

**Measurement rules and counts.** Each method is measured for at least 60 seconds and at least 1,000 runs (MLPerf single-stream rule). The actual counts are higher for faster methods: TensorRT FP16 7,193–7,301 runs, TensorRT FP32 4,848–4,904, TensorRT INT8 4,619–4,649, ONNX FP32 3,218–3,230, ONNX FP16 2,622–2,626, ONNX INT8 1,906–1,916 (`runs` in `summary.csv`). Within a session, methods were measured alternately with the order changed each round (ABAB).

**Energy.** From the mean board power $\bar P$ and the power when doing nothing $P_{\text{idle}}$ (average of before and after the measurement), the extra energy used by one inference is defined as

$$E=(\bar P-P_{\text{idle}})\,\bar L$$

Power is `VDD_IN` (whole-board input) from `tegrastats`, the request interval is 100 ms, and one measurement yielded 519–521 samples. Idle power is the average of 60 seconds before the start and 60 seconds after the end (clocks fixed), and it differs by session: `bench_run_int8` 5.369 W (before/after difference 0.459 W), `run_fp32` 5.856 W (0.419 W), `run_trt32` 5.645 W (0.091 W). So the absolute value of $E$ is not compared across sessions, only the ratio with TensorRT FP16 in each session set to 1.00. The session with the smallest before/after idle difference is `run_trt32`. No cross-check with an external power meter was done.

### 5.2 Conversion path and number formats

![Conversion path: six branches from one folded model](./assets/fig1_pipeline.png)  

- **Same parent, converted separately.** ONNX FP16 and TensorRT FP16 are not the same FP16 file. Both start from the folded FP32; ONNX runs the FP16 model made by a conversion script as it is, and TensorRT reads the FP32 model and builds an engine while allowing FP16 (per-layer precision is decided by TensorRT and was not checked for this engine). They are measured with the same input and the same metrics, so the comparison holds, but "FP16" does not mean exactly the same computation on both sides.
- **Folded (padding merged).** Padding is surrounding the edge of the image with zeros for a convolution (vision padding). MoViNet uses TensorFlow-style "same" padding, and in ONNX this becomes 55 explicit `Pad` nodes. TensorRT 10.3 refused to build at the first layer with `SliceConvolutionFusion on /conv1/Pad: Cannot add shapes of unequal rank` (presumed to be a fusion-stage problem; not confirmed officially). The TensorRT documentation's fusion list has an item that merges "padding + convolution" into one convolution (TensorRT Layer Fusion Catalog), and the folding below does the same kind of fusion in advance.
- The fix was to absorb the constant-zero-padding `Pad` into the padding attribute (`pads`) of the `Conv` right after it. 51 of 55 were folded (4 lead into average pooling and were not folded), the maximum output difference between the folded graph and the original was 0.00000000, and top-1 was the same (re-run on 12/20 with the same-input model to confirm). The reason for the 4 not folded was left in the script log as "not connected to only one Conv". This work is to make conversion possible, not to raise performance.

The scale of number formats (FP32, FP16, INT8) and the sources of error are in Appendix C. The conclusions needed in the main text are as follows.

- Number formats have fixed slots, so values are not split but **rounded**. Losing information is the premise.
- FP16: maximum relative rounding error about $2^{-11}\approx0.05\%$, and infinity beyond 65,504.
- INT8: the step $s$ is set by the range of the calibration data, and if there are outliers most values become coarse. The TensorRT path uses symmetric quantization with zero-point 0 (Section 5.4).
- Even if the model is INT8, there is no gain unless the executor uses INT8 kernels (QDQ, Appendix C).

**Observations and principles.**

| Observation | What it was read as by principle | Status |
|---|---|---|
| FP16 maximum logit difference 0.026, top-1 16/16 | The grid error is about 0.05% relative, so the output also shifts only slightly | Measurement agrees with the principle. Not checked per layer |
| Large accuracy drop of ONNX INT8 | Possibly the effect of scale and outliers | Cause not identified |
| No speed gain of ONNX INT8 | Q/DQ runs separately between float `Conv` nodes | Confirmed by profile. Actually slower than FP32 on the same runtime (31.37 vs 18.61 ms) |
| FP16 slower than FP32 on ONNX Runtime (22.86 vs 18.61 ms) | Not identified | Cause not identified (on TensorRT FP16 is faster than FP32) |
| TensorRT faster than ONNX Runtime | Possibly engine building (layer fusion, kernel selection) | General explanation. Not identified for this model |
| TensorRT INT8 slower than FP16 (not faster than FP32) with a large accuracy drop | The candidates in Section 5.4 below (mixed-precision boundaries, excluded layers, calibration range) | Cause not identified, first item of the follow-up plan |

![Error and decision margin](./assets/fig3_error_margin.png)  

**Measurement record.**
- FP16 conversion: the converter is `onnxruntime.transformers.float16` with `keep_io_types` on, leaving only inputs and outputs in FP32 (`movinet_a0_folded_fp16.onnx.convert.json` records the source hash `0a118a1bf661d2f1` and result hash `c97ce21384b07587`). This converter has a default block list of operations kept in FP32 (ONNX Runtime Float16 documentation), but counting the resulting graph, of 199 weights 183 were FP16 and 16 were INT64 constants, with no FP32 weights, and `Cast` was only 2 nodes that seem to be for input/output (operations: `Conv` 83, `Mul` 82, `Sigmoid` 63, `GlobalAveragePool` 16, `Add` 15, etc.). So all compute nodes are FP16. The reason this converted result is slower than FP32 on ONNX Runtime (22.86 vs 18.61 ms) was not identified. Running 16 inputs made from real clips through FP32 and FP16 on the same executor (ONNX Runtime CUDA), the maximum logit difference was 0.026 (mean 0.004), top-1 agreement was 16/16, and there were no NaN or infinity.
- TensorRT FP16 engine: built once with `trtexec --onnx=movinet_a0_folded.onnx --fp16` (2026-12-10, 25 W, TensorRT 10.3.0), and the engine hash (`b209d894153c`) was checked against the measurement record. The maximum logit difference between the engine and the FP32 ONNX was 0.017–0.026 on 3 random inputs and 0.025 on 1 real video, with the same top-1 in all. Over all 30 clips, top-1 agreed 30/30, the maximum logit difference was 0.040, and the maximum $p(\text{fire})$ difference was 0.0057.

### 5.3 Backend comparison

**Table 1.** Six cells of runtime × precision. Latency is the 3-round mean (min–max across rounds), and the ratio is the value with TensorRT FP16 in the same session set to 1.00. $E$ is the extra energy used by one inference (idle power excluded), and absolute values are not compared across sessions.

| Runtime / precision | Mean latency (ms) | Latency ratio | $p_{99}$ (ms) | Throughput (clips/s) | Mean power (W) | $E$ (mJ) | $E$ ratio | Session |
|---|---|---|---|---|---|---|---|---|
| TensorRT FP16 | 8.23 (8.23–8.25) | 1.00 | 8.64 | 121.4 | 9.42 | 31.1 | 1.00 | `run_trt32` (reference) |
| TensorRT FP32 (`--noTF32`) | 12.31 (12.23–12.37) | 1.50 | 12.95 | 81.2 | 10.00 | 53.6 | 1.72 | `run_trt32` |
| TensorRT INT8 | 12.95 (12.90–12.99) | 1.57 | 13.10 | 77.2 | 9.17 | 49.3 | 1.59 | `bench_run_int8` |
| ONNX FP32 | 18.61 (18.57–18.65) | 2.26 | 20.88 | 53.7 | 11.62 | 107.2 | 3.65 | `run_fp32` |
| ONNX FP16 | 22.86 (22.85–22.88) | 2.76 | 22.99 | 43.7 | 10.80 | 124.2 | 4.00 | `bench_run_int8` |
| ONNX INT8 (ORT default) | 31.37 (31.31–31.48) | 3.80 | 35.79 | 31.9 | 11.38 | 173.4 | 5.91 | `run_fp32` |


- **There are three sessions.** The six cells were not all measured in one session. TensorRT FP16 was included in each session, and only the ratio divided by that value is compared across sessions. The mean latency of TensorRT FP16 was the same in all three sessions at 8.23–8.27 ms.
- **The TF32 conditions differ.** The TensorRT FP32 engine was built with `--noTF32` (strict FP32). ONNX Runtime FP32 was measured with the default options of the CUDA executor, and whether TF32 was on under these options was not checked (the documentation seems to say the default is on, and if it was on, the value is a TF32-mixed computation and hardly deserves the name "FP32"). So the two FP32 cells of the table are not guaranteed to be the same computation, and I do not decompose the runtime effect and the precision effect as a product. In the second stage the TF32 condition will be matched and measured again.
- **What can be read.** TensorRT was faster and used less energy than ONNX Runtime at the same precision (FP16: 2.76× and 4.00×). ONNX Runtime actually became slower as precision was lowered (FP32 18.61, FP16 22.86, INT8 31.37 ms). TensorRT became faster from FP32 → FP16, but INT8 was similar to FP32 (12.95 vs 12.31 ms, about 5% slower). INT8 energy was about 8% lower than FP32 (ratio 1.59 vs 1.72, a ratio comparison because the sessions differ). The cause on the ONNX Runtime side was not identified.

**Table 1-2.** Detail of the comparison that changes only the runtime at the same precision (FP16) (`bench_run_int8` session, 3-round mean).

| | ONNX FP16 (CUDA) | TensorRT FP16 |
|---|---|---|
| Mean latency $\bar L$ (ms) | 22.86 (22.85–22.88) | 8.27 (8.21–8.34) |
| $p_{50}$ (ms) | 22.86 | 8.24 |
| $p_{95}$ / $p_{99}$ (ms) | 22.93 / 22.99 | 8.62 / 9.05 |
| $p_{99}/p_{50}$ (rounds 2, 3) | about 1.005 | 1.014, 1.021 |
| Throughput (clips/s) | 43.7 | 120.8 |
| Mean power (W) | 10.80 | 9.12 |
| $E$ (mJ/run) | 124.2 | 31.1 |
| Board RAM increase, peak − start (MB) | 702 (693–710) | 478 (474–480) |
| Board RAM peak (MB) | 2569 | 2343 |
| top-1 agreement with FP32 (30 clips) | 30/30 | 30/30 |
| Maximum logit difference | 0.026 | 0.040 |
| Maximum Tj (°C) | 55.5 | 53.7 |

n = 3 rounds. The agreement in Table 1-2 was compared with the FP32 (ONNX) output over all 30 clips (the comparison over the final 80 clips is in Section 5.5.3). Agreement and logit difference come from the precision and do not depend on the measurement round.

![Mean latency and energy per inference for the six cells](./assets/fig9_bench_six_cells.png)  

- TensorRT FP16 has a 2.76× shorter mean latency than ONNX FP16 and a 4.00× smaller $E$ (22.86/8.27 and 124.2/31.1 are 4.00 before rounding). Same model, same input, same FP16 condition.
- **Tail latency.** The mean and $p_{50}$ are stable across rounds. TensorRT FP16 had a long tail only in round 1 (mean 8.337 ms, $p_{99}$ 10.406, maximum 14.902, cov 5.416%, $p_{99}/p_{50}$ 1.264). Rounds 2 and 3 had $p_{99}$ of 8.321 and 8.436 ms, cov of 0.647% and 0.640%, and $p_{99}/p_{50}$ of 1.014 and 1.021. The $p_{99}/p_{50}$ of ONNX FP16 was about 1.005 in all three rounds, and TensorRT INT8 was about 1.007–1.016.
- **Round 1 had concurrent work (marked).** During round 1, other (interactive) work was running alongside the measurement, and in rounds 2 and 3 all other processes were turned off. In the round-1 latency file, 163 of 7,193 values exceeded 9.5 ms, concentrated in the first half, and none appeared in the second half after the concurrent work was turned off. The only evidence that concurrent work is the cause is the time correspondence, so it is not confirmed. So the round-1 values are kept in the table but marked "concurrent work present", and rounds 2 and 3 are used for the representative tail latency. The conclusion on mean latency is the same in all three rounds.
- **Memory.** Board RAM grew less for TensorRT FP16 (about 478 MB) than for ONNX FP16 (about 702 MB). The RAM increase in round 1 (with concurrent work) was also the same as in the other rounds. This value includes memory shared by CPU and GPU and engine loading, and is not a per-process value.

**Cause.** Profiling the ONNX FP16 model (238 nodes, mean of 23 inferences), all nodes ran on the CUDA executor and there were 0 GPU↔CPU copy nodes. 84% of the time (56.96 / 67.61 ms) was taken by the 83 `Conv` nodes. So operations falling back to the CPU are not the reason for the slowness; the implementation ONNX Runtime chose for this model's 3D convolutions is slower than TensorRT's. The reason TensorRT is faster (layer fusion, operation selection) was not identified. Turning on profiling inflates time to about 3 times the real value (67.6 ms vs the measured 22.9 ms), so it is interpreted only as ratios.

### 5.4 Quantization

In INT8 (integers), the rule for turning a real number $x$ into an integer $q$ is set by a ratio $s$ (scale) determined from the value range of the calibration data and the position of zero $z$ (zero-point).

$$q=\mathrm{clip}\big(\mathrm{round}(x/s)+z,\ q_{\min},\ q_{\max}\big),\qquad \hat x=s\,(q-z)$$

Here $x$ is the original real value, $s$ (scale, the grid step) is how much one integer step is in real terms, $z$ (zero-point) is the integer position at which real 0 sits (0 in symmetric quantization), and $q$ is the INT8 integer (−128 to 127). For example, if the value range is $[-6, 6]$, then $s=6/127\approx0.047$, $x=1.0$ gives $q=\mathrm{round}(1.0/0.047)=21$, and the restored value is $21\times0.047\approx0.99$. Values outside the range are clipped to $q_{\min},q_{\max}$. $s$ is a step, not a reduction ratio, and the wider the range (the more outliers), the larger $s$ becomes and the coarser the values.

$\hat x$ is the value restored from the integer, and its difference from $x$ is the quantization error. Static quantization fixes $s$ and $z$ in advance with calibration clips, and dynamic quantization decides them at run time for each input. This project uses only the static method, which fits the TensorRT path and lets me control the calibration data. The calibration clips are the `cal` split (odd-numbered existing clips and the 100s), and the 200s are for the final evaluation and are not used for calibration.

**What was tried.** The quantized models are Q/DQ ONNX made with ONNX Runtime's `quantize_static`, and the two paths read them differently.

| Path | Setting | Result |
|---|---|---|
| ONNX Runtime INT8 (default) | QDQ format, MinMax calibration, per-channel weights, 30 calibration windows | top-1 13/30 (CUDA), 16/30 (CPU). No speed gain (profile) |
| ONNX Runtime INT8 (option variants) | Variants changing operation types, excluded layers, etc. | top-1 9–13/30 |
| TensorRT INT8 | Symmetric MinMax Q/DQ ONNX made with `quantize_static`, bias kept in FP32 (`--float-bias`), only `Conv` quantized (`--op-types Conv`), 4 shortcut `Conv` excluded (`--exclude`), built with `--int8 --fp16` | Engine build succeeded (334 s, 5.85 MB = 5.58 MiB, hash `57ca2207bf87`). top-1 1/30 |

The TensorRT INT8 build went through three errors, and each fix is in the setting above (the symptoms, causes, and fixes of the 3 errors are in Appendix B).
- Activations were quantized symmetrically (zero-point 0). The TensorRT documentation explains that it uses symmetric quantization for activations and weights (NVIDIA, Working with Quantized Types).
- The build option `--int8 --fp16` lets layers not marked with Q/DQ run in FP16. So this engine may mix INT8 layers and FP16 layers, and which precision was used per layer has not been checked yet.
- The reason for excluding the 4 shortcut `Conv` nodes (`res.1` of `b0_l0`, `b1_l0`, `b2_l0`, `b4_l0`) is my interpretation of the log of error 3 (there is no INT8 kernel for the average pooling at that location), and it was not directly confirmed from a kernel list.

**Source and calibration of the TensorRT INT8 engine.** The engine was built from `movinet_a0_int8_conv_x.onnx` (3.92 MB). It is a different file from `movinet_a0_int8.onnx` (4.12 MB, asymmetric), the result of the ONNX Runtime default settings of the same `quantize_static`. There are 30 calibration inputs, taken with 2.0-second windows at 0.5-second intervals from 15 calibration clips (fire `fire_001, 003, …, 019` and control `idle_001, 003, …, 009`, all odd numbers of the existing clips) (20 fire, 10 control). Checking with `check_qdq_zp.py`, the zero-points of all 79 weight Q/DQ nodes and 316 activation Q/DQ nodes were 0 (symmetric). Clips from the 100s and 200s were not used in this calibration.

**Table 2.** Comparison that changes only the precision within the same runtime. The reference is always the FP32 (ONNX) output.

| | TensorRT FP16 | TensorRT INT8 | ONNX FP32 | ONNX INT8 (default) |
|---|---|---|---|---|
| Mean latency (ms) | 8.27 | 12.95 | 18.61 | 31.37 |
| $p_{99}/p_{50}$ (rounds 2, 3) | 1.014, 1.021 | about 1.007–1.016 | about 1.005, 1.18, 1.19 | about 1.14–1.15 |
| $E$ (mJ/run) | 31.1 | 49.3 | 107.2 | 173.4 |
| Model (engine) size (MB) | 7.89 (engine) | 5.85 (engine) | 12.93 | 4.12 |
| Board RAM increase, peak − start (MB) | 478 (474–480) | 483 (479–488) | | |
| top-1 agreement | 30/30 | 1/30 | — | 13/30 (CUDA), 16/30 (CPU) |
| Maximum logit difference | 0.040 | 18.10 | — | 5.91 (CUDA), 6.19 (CPU) |
| Maximum $p(\text{fire})$ difference | 0.0057 | 0.42 | — | 0.22 |
| Layers not quantized | — | 4 shortcut `Conv` excluded; operations other than `Conv` are not INT8 | — | 83 nodes went to the CPU |

The sizes in Table 2 are values measured with `ls -l --block-size=K` converted to MB (10⁶ bytes) (in MiB: TensorRT FP16 engine 7.52, INT8 engine 5.58, ONNX FP32 12.33, ONNX INT8 3.93). Latency and $E$ come from different sessions (Table 1), so ratios are not read across.

**Accuracy.** TensorRT INT8 agreed with the FP32 (ONNX) top-1 on only 1/30. The maximum logit difference was 18.10, about 450 times that of TensorRT FP16 (0.040), and the maximum $p(\text{fire})$ difference was 0.42 (0.0057 for FP16). ONNX Runtime INT8 (default) was 13/30 and 16/30 with a logit difference of 5.9–6.2. The output changed greatly on both INT8 paths.

**Ties in the INT8 logits.** Re-running all 80 clips (engine hash `57ca2207bf87`), the TensorRT INT8 logits had a **maximum value tied across several classes** in every clip (4–39 classes per clip, about 19 on average). The class picked as top-1 was `answering questions` in 60 of 80 clips. The 4 clips of the 4/80 top-1 agreement (`fire_013`, `fire_110`, `fire_210`, `idle_102`) are all clips where the top-1 of ONNX FP32 was also `answering questions`. When there is a tie, which class becomes top-1 is decided by the sorting method, so this 4/80 is better seen as an overlap with tie handling than as a sign that precision was preserved. The cause of the ties was not identified. The values may have hit a limit at the maximum side and been clipped, or the steps of the output values may be coarse so that many identical values arise. Saving the logits to a file and looking at how many distinct values there are and whether the FP32 top-1 class is inside the tie set would separate the two, and I place this as the first step of the second-stage plan. In the same re-run, counting only the 30 clips numbered in the 200s, the agreement is 1 (`fire_210`).

The agreement of quantization with the FP32 output here means "how much the decision shifted", and the fire detection performance itself is looked at separately in Section 5.5.

**Speed and energy.** TensorRT INT8 was slower than FP16 (mean 12.95 ms vs 8.27 ms, 1.57×). $E$ was also 1.59× larger at 49.3 mJ vs 31.1 mJ. Compared with the TensorRT FP32 engine (12.31 ms), INT8 was also about 5% slower and only about 8% lower in energy (ratio to FP16: 1.59 vs 1.72). Compared with ONNX FP16 (22.86 ms), INT8 is 1.77× faster, but within TensorRT, FP16 is faster. ONNX Runtime INT8 (default) was 31.37 ms, 1.69× slower than FP32 (18.61 ms) on the same runtime. Memory also did not shrink with INT8 (about 483 MB) compared to FP16 (about 478 MB). The cause was not identified. Candidates are the format-conversion (reformat) layers between INT8 and FP16 layers, the 4 excluded `Conv` nodes and operations other than `Conv` not being INT8, and engine loading and the CUDA context dominating memory in this small model. All are guesses, and per-layer time has not been looked at yet.

**Table 3.** Size, accuracy, speed, and energy in one table (this device, these 30 clips, the result of one MinMax setting).

| | Model size | top-1 vs FP32 | Mean latency (ms) | $E$ (mJ/run) |
|---|---|---|---|---|
| ONNX FP32 | 12.93 MB | — | 18.61 | 107.2 |
| ONNX FP16 | 6.74 MB | 30/30 | 22.86 | 124.2 |
| TensorRT FP32 | 14.38 MB (engine) | not measured | 12.31 | 53.6 |
| TensorRT FP16 | 7.89 MB (engine) | 30/30 | 8.27 | 31.1 |
| TensorRT INT8 | 5.85 MB (engine) | 1/30 | 12.95 | 49.3 |
| ONNX INT8 (default) | 4.12 MB | 13/30 (CUDA) | 31.37 | 173.4 |

![Size, accuracy, speed](./assets/fig10_size_accuracy_speed.png)  

What can be read is that on all three axes of accuracy, speed, and energy, TensorRT INT8 is worse than TensorRT FP16. In size, the INT8 engine (5.85 MB) shrank to about 0.45× the FP32 ONNX model (12.93 MB) and about 0.74× the TensorRT FP16 engine (7.89 MB). But that buys the loss in accuracy and speed with this size gain, and on this device the FP16 engine is already small at 7.89 MB, so the size gain of INT8 is not large. This result is about this device, this model, these clips, and one MinMax calibration setting, and it is not a claim about INT8 quantization in general.

**Follow-up (second stage) plan.** Not done yet. The first stage ends with measurement and recording, and what follows is the order for narrowing down why INT8 is worse than FP16.
0. Check why INT8 is slow with TensorRT per-layer time (format-conversion layers, the effect of the 4 excluded `Conv` nodes).
1. Improve calibration (calibration data and method: MinMax → Percentile/Entropy).
2. Look at per-layer sensitivity (take one layer at a time out of INT8 and measure the accuracy change).
3. Build mixed precision that keeps only sensitive layers in FP16. This extends the same `--exclude` approach.

QAT, which compensates accuracy loss by training, requires retraining the model, so it is outside the scope of this project and left as future work (Section 1.4).

### 5.5 Evaluation clips

This section looks at the part of RQ2 asking whether real detection survives when runtime and precision are changed.

#### 5.5.1 Design

Clips I filmed myself (monitored behavior and controls) are used. This evaluation looks not at the model's ability to distinguish classes but at how well the monitored behavior is detected.

- **Data totals.** 80 clips (50 fire = 20 existing + 10 in the 100s + 20 in the 200s, 30 controls = 10 + 10 + 10) and 8 five-minute videos (40.3 minutes).
- **Numbering and splits.** Exploration/tuning uses the 100s (`fire_101`–`110`, `idle_101`–`110`) and is used for calibration. The final evaluation uses the 200s (`fire_201`–`220`, `idle_201`–`210`). The existing clips (below 100) are split with odd numbers for calibration and even numbers for evaluation. Final numbers are reported only on the 200s clips.
- **The existing even clips were exposed.** When I diagnosed the window evaluation with the existing 30 clips, I also looked at the results of the evaluation split (even). This split is already "seen data", so it is not used in the final evaluation and the newly filmed 200s are used.
- **Final set design (12/17 filming plan).** Only the stand lamp is used for lighting (room lighting was weak for detection in exploration, Section 5.5.2), and 20 fire clips and 10 controls are filmed at the same desk. The fire clips are 10 colored and 10 plain candles, with angles of 8 frontal, 6 left 45°, and 6 right 45°. The controls are 3 standing still with the fire on, 3 only making the lighting posture, and 4 others. The filming order was mixed so that conditions are not clustered. Detection under room lighting is out of scope this time.
- **Window evaluation.** With a 2-second window and 0.5-second step, $p(\text{fire})$ is computed per window, and if $\theta$ or more continues for $N$ consecutive windows it counts as an event. The cooldown is 30 seconds.
- **Choosing $\theta$ and $N$.** They are set once from the FP32 (ONNX) output on the calibration clips, and the same values are used for FP16 and INT8. They are not tuned per engine. They are not chosen with the evaluation clips.
- **Rule for choosing $\theta$ and $N$ (fixed before filming).** The candidates are the $\theta$ grid × $N$=1–3. Keep only combinations with 0 events on the calibration negatives (15 `cal` control clips and all the 5-minute videos), and among them choose the one with the highest recall on the calibration fire clips (20). Ties go to the larger $\theta$, and if still equal to the larger $N$ (`final_report.py select`). Since the 5-minute videos are used both for this selection and for the upper bound of false detections per hour, this is noted in the table.
- **Metrics.** Recall (the fraction of fire clips with an event), false detections on control clips, and false detections per hour on the 5-minute negative videos. The 95% interval of a clip proportion is the Wilson interval, and the difference between engines is seen with a paired comparison that counts the clips whose decision changed on the same clips (exact McNemar test). When there are 0 events, the 95% upper bound is roughly 3 ÷ observation time (rule of three).
- **Reporting numbers.** The numbers of all clips are reported. I do not pick only some. The demo GIF can use a well-detected clip, but it is labeled "a selected clip".

**Filming conditions (existing 30).** One person, one place (in front of a desk), videos recorded from the MacBook built-in camera with QuickTime Player (`.mov`, 1280×720, about 30 fps, all 30 checked) used as they are, with the upper body visible in the frame. They are reduced to 172×172 at the model input (the width is squeezed to reduce, with no cropping). For safety, all fires were lit with the right hand; candles were two stick types (different colors); angles were frontal and about 45°; lighting was two kinds, bright with room lights on and medium with only the stand lamp on, and a darker condition was not filmed because the skeleton would likely not be caught. The distance is one, and clothing is short sleeves and light colors. All fire clips are under 10 seconds. The number of clips is 30 (20 fire `fire`, 10 control `idle`).

- **Conditions that changed during filming.** `fire_005` had a large fire and two ignitions (author's record). After that, for safety, I tilted the lighter more and reduced its output (the clip from which it applied needs checking). This change overlaps with clip numbers, so it is treated as a confounder in the analysis.
- **Condition record.** Conditions per clip (candle type, lighting, angle, subjective flame size `flame_subj`) are in `conditions.xlsx`. Split by condition there are only about 5 clips per cell, so no statistical claims can be made and it stays at observational description.
- **Control `idle`.** A mix of waving hands, the lighting posture (without lighting a fire), and staying still, used to see whether false detections occur.

#### 5.5.2 θ and N of the detection rule, and lighting

If only 8 frames are taken from a whole clip, the short moment in which the flame is visible is buried (`fire_003` was 0.001 in the whole-clip decision and at most 0.22–0.45 in the window evaluation), so the window evaluation is used. This section summarizes the grounds for choosing θ and N of that rule, and the details of the window-evaluation table, the diagnosis of the existing clips, the 100s exploration, and the lighting test are in Appendix E.

**Why lighting is controlled to one kind.** In the 30 fire clips combining the existing 30 and the 100s, the stand lamp was detected better than room lighting (θ=0.1, 2 or more consecutive windows: 9/17 vs 0/13, Fisher p=0.003). But this hypothesis was formed after looking at existing data, the colored candles were all under the stand lamp so candle color and lighting cannot be separated, and looking at the 100s alone the evidence is weak (2/5 vs 0/5, p=0.44). The cause was not identified. So the final evaluation fixes lighting to the stand lamp and states that room lighting was not evaluated (details in Appendix E).

**When θ is lowered.** On the 20 calibration fire clips (10 odd existing + 10 from the 100s), 15 calibration control clips, and 8 five-minute videos (40.3 minutes in total, Section 5.5.4), I swept combinations of the detection rule with the FP32 (ONNX) output (`final_report.py select`). False detections on the 15 calibration control clips were 0 for every combination. Each cell of the table is "calibration recall (number of events in the 8 five-minute videos)".

| θ | N=1 | N=2 | N=3 |
|---|---|---|---|
| 0.5 | 2/20 (0) | 0/20 (0) | 0/20 (0) |
| 0.2 | 7/20 (1) | 3/20 (0) | 2/20 (0) |
| 0.1 | 14/20 (1) | 5/20 (0) | 3/20 (0) |
| **0.07** | 16/20 (2) | **7/20 (0)** | 3/20 (0) |
| 0.05 | 17/20 (2) | 9/20 (1) | 5/20 (0) |
| 0.03 | 17/20 (3) | 9/20 (2) | 7/20 (0) |
| 0.005 | 17/20 (8) | 10/20 (4) | 8/20 (2) |

(Only some θ values are copied into the table. All 36 combinations are in the output of `final_report.py select`, and false detections on controls are all 0.)

![θ·N selection grid](./assets/fig_theta_n_grid.png)  

- Most positive windows of detected fire clips are one or two isolated spikes, so recall drops sharply when N is raised. There are 3 clips that are not caught with any θ (`fire_001`, `013`, `101`, maximum probability 0.001 or less).
- Applying the rule (Section 5.5.1) gives **θ=0.07, N=2** (calibration recall 7/20, 0 events on controls and on all 8 five-minute videos). θ=0.03, N=3 also has 7/20 with 0 events, so it is a tie, and by the rule the larger θ was chosen. This value was written down before evaluation and was not changed afterward.
- **The provisional 0.05, 1 was withdrawn.** When only 2 five-minute videos existed, θ=0.05, N=1 (17/20) was the result of the rule. When videos with motions that do not light a fire (flicking the lighter on and off, and a lit candle) were added, this value produced an event in `long_007` (Section 5.5.4), failing the rule (0 events on controls and long videos) and being eliminated. As a result the calibration recall dropped from 17/20 to 7/20. It was a choice that prevents false detections at the cost of missing fire clips.
- **The direction of lowering θ was not decided blind.** When deciding the direction, I looked at the maximum probabilities of all 30 existing clips (including the even ones exposed for evaluation). So the numbers in this section are exploration, and the only clean validation is the 200s clips.

#### 5.5.3 Final evaluation (200s)

Evaluated with the 200s clips filmed on 12/19 (stand lamp, 20 fire clips + 10 controls). The commands and files are in Appendix D.

- $\theta=0.07$, $N=2$ (chosen from the calibration-clip FP32 output by the rule in Section 5.5.1, see Section 5.5.2). The same values are used for the three engines.

**Table 4.** Decisions per engine (200s clips, same $\theta$, $N$). The window evaluation was run on ONNX FP32, TensorRT FP16, and TensorRT INT8, and ONNX FP16 was not run in this evaluation (whole-clip agreement is below).

| | ONNX FP32 (reference) | TensorRT FP16 | TensorRT INT8 |
|---|---|---|---|
| Detected (TP) / missed (FN) on fire clips | 18 / 2 | 18 / 2 | 0 / 20 |
| Recall (20 fire) | 18/20 (90.0%) | 18/20 (90.0%) | 0/20 (0%) |
| Recall 95% interval (Wilson) | 69.9–97.2% | 69.9–97.2% | 0–16.1% |
| False detections on controls (FP) / normal (TN) | 0 / 10 | 0 / 10 | 0 / 10 |
| False-detection rate 95% interval (upper bound) | 0–27.8% | 0–27.8% | 0–27.8% |
| Clips with a decision different from ONNX FP32 | — | 0 | 18 |
| Window $p(\text{fire})$ difference from ONNX (mean / max, 436 windows) | — | 0.0005 / 0.013 | 0.057 / 0.739 |
| Events in the 40.3 minutes of five-minute videos | 0 | 0 | 0 |

- **Recall and false detections are looked at together.** Recall is the fraction of fire clips with an event, and false detection is the fraction of fire-free clips with an event. Our rule was set to prevent false detections first (Section 5.5.1), and the price is recall. Observing 0 false detections does not mean a false-detection rate of 0 (upper bound 27.8% for 10 controls, and about 4.5 per hour for 40.3 minutes of five-minute video).
- **Differences between engines.** TensorRT FP16 has 0 clips whose decision differs from ONNX FP32 (exact McNemar test p=1.000; the test is meaningless because no clips differ). For TensorRT INT8, on 18 fire clips ONNX FP32 detected and INT8 missed, with none the other way (p≈7.6×10⁻⁶). INT8 had a window maximum probability of 0.001 or less on all 20 fire clips (0.167–0.739 for ONNX FP32). So INT8's "0 false detections" and "0 events in the five-minute videos" are not a benefit but the result of probabilities being pushed near 0 for every input.

![Per-clip maximum p: ONNX FP32 vs TensorRT FP16, INT8](./assets/fig_engine_agreement.png)  

- **The 2 missed.** `fire_205` (one window at or above θ, t=1.43 s p=0.384) and `fire_209` (0.083 at 0.47 s, 0.230 at 1.87 s, not consecutive). Both were stand lamp, colored candle, and lighting motion, with left 45° and right 45° angles. If the rule had been changed to N=1, 20/20 would have been detected (supplementary information), but the rule was not changed.
- **Calibration recall (7/20) and evaluation recall (18/20) differ greatly.** We expected the evaluation recall to be similarly low, and we were wrong. The calibration fire clips included ones filmed under room lighting (room lighting was weak for detection in exploration, Appendix E), and the final evaluation is stand lamp only. This may be the cause, but this data alone cannot assert that it is due to lighting. 18/20 is a value for the stand lamp, one place, one person, and room lighting was not evaluated.
- **Engine agreement (whole-clip input, existing + 100s + 200s, 80 clips).** Against ONNX FP32, top-1 agreement is 80/80 for ONNX FP16 (maximum logit difference 0.028, maximum $p(\text{fire})$ difference 0.0017), 80/80 for TensorRT FP16 (0.046, 0.0057), and 4/80 for TensorRT INT8 in `agreement.csv` (maximum logit difference 18.10, maximum $p(\text{fire})$ difference 0.51). The number of clips where the top-1 class of all four engines is the same is also 4/80. These 4 seem to be coincidental overlaps on clips where the maximum INT8 logit is tied (Section 5.4).
- **Skeleton.** In all 80 clips, the mean fraction of frames in which a person was caught is 1.000 (minimum 0.996), and the median extraction speed was 11.2 fps.

**Probability curves and skeletons of three samples.** Three of the evaluation fire clips are picked and their curves and skeletons are placed side by side. The curve is the per-window $p(\text{fire})$ of TensorRT FP16, and the values in the list are $p$ at the moment of detection.

![Per-window p(fire) of fire_212, fire_206, fire_213](./assets/fig_samples_curves.png)  

| `fire_212` | `fire_206` | `fire_213` |
|:---:|:---:|:---:|
| ![fire_212 skeleton](./assets/skeleton_fire_212.gif) | ![fire_206 skeleton](./assets/skeleton_fire_206.gif) | ![fire_213 skeleton](./assets/skeleton_fire_213.gif) |
| 60 frames, both wrists 72% | 59 frames, both wrists 100% | 48 frames, both wrists 85% |

The skeletons are not what the server received; they were re-extracted offline from the same clips with the same settings (complexity 1, confidence 0.5, 640 width, 10 fps) (MediaPipe 0.10.18, Docker). The segments are 0–6 s for `fire_212` and `fire_206`, and 4.3–10.3 s for `fire_213`. In all three clips the lower body is outside the frame, so the pelvis is hardly caught (both pelvis points 0%, 12%, 0%). The ratio in this table is "the fraction of frames in which the joint was caught with visibility of 0.5 or more".


![95% intervals of recall and false detections per engine](./assets/fig12_final_eval.png)  

#### 5.5.4 Long fire-free video (5 minutes)

I filmed 8 videos of 5 minutes each with everyday motions without fire and motions similar to lighting a fire (no ignition), and ran them with `eval_long.py` (40.3 minutes in total, 2-second windows / 0.5-second step, 30-second cooldown). With 0 events, the 95% upper bound of false detections per hour is roughly 3 ÷ observation time, which is about 4.5 per hour for 40.3 minutes (0.672 hours). Because the observation time is short, I do not write "there are no false detections"; I write "none were observed in this time, and the upper bound is about this".

The sixth to eighth are negative videos deliberately made hard to detect. No lighting motion is made, and only a lit candle or a lighter flame is visible.

| Video | Content | Length (s) | Window max $p$: FP32 | TensorRT FP16 | TensorRT INT8 |
|---|---|---|---|---|---|
| `long_001` | Everyday (cutting with scissors, reading, charging a phone, tidying the desk) | 302 | 0.0049 | 0.0048 | 0.0009 |
| `long_002` | Everyday | 305 | 0.0035 | 0.0035 | 0.0007 |
| `long_003` | Piano practice | 304 | 0.0009 | 0.0009 | 0.0021 |
| `long_004` | Eating snacks | 301 | 0.0054 | 0.0055 | 0.0008 |
| `long_005` | Opening a parcel | 302 | 0.0014 | 0.0014 | 0.0021 |
| `long_006` | Lit candle + folding laundry (no ignition motion) | 302 | 0.0096 | 0.0095 | 0.0008 |
| `long_007` | Flicking the lighter on and off + lit candle + tidying the desk | 302 | **0.4961** | 0.4925 | 0.0018 |
| `long_008` | Flicking the lighter on and off + making coffee | 300 | 0.0740 | 0.0737 | 0.0017 |
| Total | | 40.3 min | 0 events (upper bound ≤4.5/hour) | 0 events | 0 events |


- **There are 0 events on all three engines** ($\theta=0.07$, $N=2$). However, the FP32 maximum probability of `long_007` was 0.496, well above θ, and it never exceeded θ for two consecutive windows, so no event occurred. If the rule had been N=1, an event would have occurred in this video (θ=0.07, N=1 gives 2 events in the 8 five-minute videos, table in Section 5.5.2).
- **The peak of `long_007`.** It is one window (0.4961) around 62 seconds of the video, concentrated in the scene of flicking the lighter on and off (about 60–75 seconds). It is higher than the video with only a lit candle (`long_006`, 0.0096) and higher than the video with only a lighter (`long_008`, 0.074). Since there is one video each, I write it only as a hypothesis: the model reacts most strongly when "the lighting motion" and "a flame" are both present (candle size alone does not explain it, see the flame-size correlation in Appendix E).
- **TensorRT FP16 is nearly the same as FP32** (maximum probability difference within 0.004). INT8 has a maximum probability of 0.0021 or less in all videos, so the 0 events are a result of insensitivity.

![Time curves of p(fire) for the five-minute negative videos](./assets/fig13_long_videos.png)  

### 5.6 Live camera test (from the edge to the server)

The evaluations so far were done on stored clip files. This section is an integration test of whether camera input, detection, clip saving, skeleton extraction, MQTT sending, server storage, and deletion of the original run as one flow. It is one person, one place, and 5 short runs, so it is not an evaluation of detection performance (performance is in Section 5.5).

**Environment.** The edge was a Jetson with a USB webcam (1280×720, 30 fps) attached, with the TensorRT FP16 engine and $\theta=0.07$, $N=2$, 2-second windows / 0.5-second step, and a 30-second cooldown applied. The deletion of the original clip was shortened with `--keep-s 60` instead of the default 10 minutes. The server was a MacBook on the same router, using `server_mqtt.py` (SQLite, with `SAFETYLENS_KEEP=0` so events are not deleted) and Docker Mosquitto (no persistence). The evaluation clips (Section 5.5) were filmed with the MacBook built-in camera and this test used the C920, so the input devices differ. The web UI was not connected (Section 3.3). Checking was done with the edge log, the server DB (`events.db`), and the server receive log (`server_recv_log.csv`). The logs, the per-window probability record (`live_windows.csv`), and the event record (`live_events.csv`) are in `communication/results/`.

**File input (`fire_212`).** Before the camera, I put a clip file into the same path. `fire_212` was detected at 4.1 seconds with p=0.400, the clip was 6.03 seconds, the skeleton was 60/60 frames, post-processing took 6–7 seconds, and the server response was `stored`. In the evaluation (Section 5.5) the same clip was detected at 3.4 seconds with p=0.28, so if the position where the windows start differs, the detection time and p differ. One event in this test was created while the broker was off, stayed in the edge buffer, and arrived about 9 minutes later when the broker was turned on. It is not a planned measurement but an observation obtained by chance.

**5 camera runs.** There were 3 runs in which an event occurred and 2 in which it did not. The lighter-only segments have their $p$ recorded separately.

| Start (KST) | Scene | Event | Notes |
|---|---|---|---|
| 22:51 | Lighter only, 3 times | `a3f3429d` | p=0.5404 at the moment of detection |
| 23:08 | Candle ignition | none | No per-window p record (the record file is written at exit, and it was uploaded before exiting) |
| 23:13 | Candle ignition | none | 2 windows exceeded θ (0.168, 0.168), but both were single windows, so $N=2$ was not met |
| 23:21 | Lighter only (about 19 s) → candle ignition about 40 s later | `76b40926` | Lighter segment p≤0.001, detected at candle ignition (p=0.1266) |
| 23:34 | Lighter only (17.4 s) → candle ignition (about 64 s) | `df9a3d78` | Lighter segment p=0.002, detected at candle ignition (p=0.0997) |

**The 3 events.**

| Event | Received (KST) | Scene | p at detection | Skeleton frames | Skeleton JSON | Post-processing | Server response |
|---|---|---|---|---|---|---|---|
| `a3f3429d` | 22:52 | Lighter only | 0.5404 | 33/59 (56%) | 32,976 chars | 7.6 s | stored |
| `76b40926` | 23:22 | Candle ignition | 0.1266 | 60/60 (100%) | 60,096 chars | 5.9 s | stored |
| `df9a3d78` | 23:35 | Candle ignition | 0.0997 | 60/60 (100%) | 60,154 chars | 6.4 s | stored |

No event was rejected by the server or failed to be stored. The confidence is the p at the moment of detection (the second of two consecutive windows), not the window maximum p. For example, `df9a3d78` is 0.0997 at the moment of detection, but the maximum of the same rising segment is 0.2108.

> **Figure.** Per-window p of the 23:34 run. The left is the whole run, and the right is around the detection.

![Per-window p(fire) of the camera run (23:34)](./assets/fig_live_candle_curve.png)

**Transfer size.** The original clip and the skeleton of the same 6-second event were compared. The original clip is a 640×360 mp4 (camera frames reduced to 640 width and saved).

| Event | Original clip | Skeleton JSON | Ratio |
|---|---|---|---|
| `fire_212` file input | 864,389 B | 60,056 chars | about 14× |
| `a3f3429d` (camera) | 780,089 B | 32,976 chars | about 24× |

The difference in ratio comes from frames in which no person was caught being left out of the skeleton (`a3f3429d` is 56%). The 1280×720 original that the camera produces is larger than this. The clip sizes of the other two camera events were not recorded. The skeleton size is the JSON string length and is almost the same as the bytes actually transmitted (all characters are ASCII).

**Observations.**
- **Candle ignition was caught only weakly.** Events occurred twice, but p was 0.1266 and 0.0997, close to θ, and there were also 2 runs without events (23:08, 23:13).
- **The response differed even for the same lighter motion.** The p of the lighter-only segment was 0.5404 in the 22:51 run (event), and 0.001 or less and 0.002 (no response) in the 23:21 and 23:34 runs. The cause was not identified. It may be a difference in scene conditions such as how long the flame was visible on screen, its position, and lighting, and using a different camera (C920) from the evaluation clips is also a variable, but which one it was was not checked. In the five-minute negative videos too, the maximum p of the lighter-only videos differed greatly from video to video (Section 5.5.4).
- **There was no response after ignition.** In the 23:34 run, p for about 80 seconds after the event (from 77 seconds to the end) was 0.001 or less.
- **The cooldown hid a stronger moment.** In the 23:21 run, p=0.438 appeared about 5 seconds after the event (63.9 s), but it was inside the cooldown so no event occurred. The p=0.3285 at 76.3 s in the 23:34 run was a single window and inside the cooldown.
- **Inference continued during post-processing.** Clip saving, MediaPipe, and sending took 5.9–7.6 seconds, but windows continued to be processed every 0.5 seconds during that time (log). Inference latency was mostly 25–35 ms, with jumps to 40–56 ms in some windows, and the cause was not identified.
- **Deletion appeared in the log.** In the 23:34 run, deletion of the clip was recorded 61 seconds after the ack, and one earlier clip was cleaned up at the start of the same run.

---

## 6. Limitations (5)

- **Measurement scope.** One device, one power mode (25 W), with clocks fixed at maximum. Power is the board sensor (`tegrastats`) value and was not cross-checked with an external power meter. It is not an instrumentation-grade external power meter as in MLPerf. Memory is the increase in whole-board RAM, not a per-process value.
- **Measurement stability.** Only 3 rounds. The mean and $p_{50}$ are stable, but $p_{99}$ and the maximum vary a lot between rounds. In this measurement that was round 1 of TensorRT FP16 (with concurrent work), and in the earlier measurement (bench_run2) $p_{99}$ fluctuated at 8.9–12.6 ms for TensorRT and 23.1–27.8 ms for ONNX. The cause was not identified. The reason ONNX Runtime is slow was also confirmed only to the extent that `Conv` takes most of the time. I also could not confirm why ONNX Runtime became slower as precision was lowered, and whether the TF32 conditions of TensorRT FP32 (`--noTF32`) and ONNX Runtime FP32 were the same (Section 5.3). The six cells are split across three sessions, and sessions are compared only by the ratio to TensorRT FP16. These results belong to this model and these settings and are not a claim about ONNX Runtime in general.
- **Data.** The final evaluation is one lighting condition (stand lamp) with 20 fire clips, 10 controls, and 8 five-minute videos (40.3 minutes), so the confidence intervals are wide (95% interval for recall 18/20: 69.9–97.2%). The detection rule θ·N was chosen with calibration clips, and the evaluation recall (18/20) came out much higher than the calibration recall (7/20); I only guess it is due to the difference in lighting composition and did not confirm it. Among the five-minute videos, `long_007` is a case that missed passing the rule by one window. Room lighting was seen only in exploration and not evaluated. The clips are limited to one person, one place, the right hand, 2 stick-candle types, 2 lighting conditions, and one distance. Environments with almost no light were not validated. A proxy class is used and no fine-tuning was done, and the pretrained probability is low, so the confidence intervals are wide. The existing even clips were exposed to diagnosis and not used in the final evaluation.
- **Skeleton quality.** The skeleton is a MediaPipe estimate, so the visibility of wrists and pelvis drops depending on clothing (sleeve length, color), composition, and posture. In the camera event where only part of the body was in the frame, a person was caught in only 33 of 59 frames (56%), and frames not caught are dropped so playback is uneven. MediaPipe's visibility value is not positional accuracy, so there were cases where it was high even when half of the body was outside the frame. Filming in short sleeves and light colors reduced this, and the same quality is not guaranteed in general environments. Detection is done by a separate model that looks at the original video, so skeleton quality is unrelated to the detection result, but it affects the amount of information available for confirmation.
- **Quantization.** Static PTQ was done with only one MinMax calibration setting. TensorRT INT8 lost a lot of accuracy and was slower than FP16, and the cause was not identified. In the INT8 logits the maximum value is tied in every clip, so the top-1 agreement (4/80) is hard to interpret (Section 5.4). The engine may mix INT8 and FP16, and per-layer precision was not checked. Calibration improvement, per-layer sensitivity, and mixed precision are follow-up plans, and QAT is out of scope. These results are for this device, this model, TensorRT 10.3.0, and these clips.
- **Time scope.** Preprocessing is not included in latency measurement (same as MLPerf). Engine build time and model loading time are separate.
- **Communication test.** One trial per condition, dummy events, 30-second interval, buffer limit 10 (test setting), and the broker-stop method also cuts the server connection. The edge network was weak. The trial with persistence on (D300p) could not show the effect because of the reconnection order. The test with a camera attached is only 5 short runs and no long-duration test was done (Section 5.6). `backend/mqtt_ingest.py` (PostgreSQL) was not tested.
- **Live test.** One person, one place, 5 runs (Section 5.6). The evaluation clips used the MacBook built-in camera and the live test used the Logitech C920, so the input devices differ and the evaluation numbers cannot be carried over to live as they are. The response to the same lighter motion differed from run to run and the cause was not identified. Because the design leaves no clip for segments without events, a missed scene cannot be reviewed on video. A stronger motion inside the 30-second cooldown does not become an event. The web UI is a prototype built with mock data and is not connected to live reception.
- **Privacy.** A skeleton is not anonymous and gait identity may remain. If the original is deleted, a false positive cannot be verified with video, and information for confirmation also decreases (it decreases more if skeleton quality is low). A skeleton has less information than the original, so it cannot be used for analysis beyond the detection rule.
- **Security.** The MQTT broker uses anonymous access and plaintext communication and is used only inside a home LAN. TLS, authentication, and buffer encryption were not implemented. It must not be exposed to the internet.
- **Not implemented.** TLS and authentication for MQTT, buffer encryption, a watchdog and start-on-boot, multi-person skeletons, skeleton noise injection, and deployment on chip (MCU)-class devices (Section 1.4).

Short conclusion: On this device (Jetson Orin Nano Super) and these clips, TensorRT FP16 was better than INT8 in latency (8.27 ms), energy (31.1 mJ), and detection (18/20 fire clips under stand lamp lighting, 0/10 false detections on controls). TensorRT INT8 was not even faster than FP32 (12.95 vs 12.31 ms) with one MinMax static PTQ setting, and detected none of the 20 fire clips. This result may be a limitation of this quantization setting rather than of the model, and cause analysis (TensorRT per-layer time), calibration improvement, per-layer sensitivity, and mixed precision are left to the second-stage plan.

---

## Appendix A. Reproduction environment

![Equipment: Jetson Orin Nano Developer Kit and USB webcam (left), the 2 candles used for filming (right)](./assets/fig14_equipment.jpg)

The left is the edge device and the USB webcam (Logitech C920), and the right is the two candles used for the ignition motion (a wax candle and a blue stick candle). The photos were taken by the author, cropped square and joined; no person appears.

The device is the Jetson Orin Nano Engineering Reference Developer Kit Super (power mode 25 W, default fan control). JetPack 6.2 (L4T R36.4.7), CUDA 12.6, Python 3.10.12, TensorRT 10.3.0, onnx 1.17.0, onnxruntime-gpu 1.23.0 (jp6/cu126), torch 2.11.0, mediapipe 0.10.18, opencv 4.11.0, numpy 1.26.4, ml_dtypes 0.5.3. cuDSS is pinned to libcudss0-cuda-12=0.7.1.4-1. A constraints file `~/pip-constraints.txt` and `PIP_CONSTRAINT` are used. An environment snapshot (`env_snapshot.txt`) is saved for each measurement.

- **Storage.** The Jetson's boot storage: `/dev/mmcblk0p1` (31 GB used of 114 GB). No additional SSD was used. The camera of the real-time entry point (`edge_live.py`) is a Logitech C920 USB webcam (`/dev/video0`, 1280×720, 30 fps), and the run results are in Section 5.6.
- **Input.** Evaluation clips: 1280×720, about 30 fps. Filming device: the MacBook (Apple M3) built-in camera, `.mov` recorded with QuickTime Player. Only the live camera test (Section 5.6) used the Logitech C920, and the equipment and candle photos (F14) were taken with a mobile phone.
- **Communication test environment.** The server ran on the MacBook with `server_mqtt.py` (SQLite) and Docker Mosquitto 2.1.4 (`eclipse-mosquitto:2`). The test broker settings are `listener 1883`, `allow_anonymous true`, and no persistence. The repository's `mosquitto/mosquitto.conf` has the same settings (the persistence line was removed).

On the Mac side, Python 3.12.16 and paho-mqtt 2.2.0.

## Appendix B. Record of trial and error

Attempt, setting, result, and cause are kept one line each in `docs/engineering-notes.md`. The ones from this measurement are the following.
- In the communication test, `D10` had the broker stopped and started by hand, so the target (10 s) and the actual offline time (31.8 s) differed. Reusing the same `--run` name makes the same `client_id` take over the session, so a new name `D10b` was used.
- When loading the engine, the warning `Using an engine plan file across different models of devices` appeared. The engine was built on the same device and its output matched ONNX, and the cause was not identified.
- The video check script, which read by skipping with frame numbers, could not read the last frame of the screen-recording `.mov`. I changed it to read sequentially from the start and pick evenly.
- The Python that creates the CSV added `\r` to the line ends and broke the `awk` output. I removed `\r` when reading (`tr -d '\r'`), and new scripts save with `\n`.

**The 3 TensorRT INT8 build errors.** The environment is Jetson Orin Nano, TensorRT 10.3.0.

| # | Symptom (log) | Cause | Fix | Check |
|---|---|---|---|---|
| 1 | `DequantizeLayer can only run in INT8/FP8/INT4` | The quantization tool quantized the bias to int32 and attached a DQ, and TensorRT accepts this DQ only in the INT8 family | `quantize_int8.py --float-bias` (bias kept in FP32) | The same phrase disappeared on rebuild |
| 2 | `Quantized constant is only allowed before DQ or PLUGIN node` | Q/DQ was attached to operations other than `Conv` (nodes with constant inputs), producing a structure TensorRT does not allow | `--op-types Conv` (only `Conv` quantized) | Node structure checked with `check_qdq_zp.py`, `show_node.py` |
| 3 | `All of the candidates were removed ... AveragePool incorrectly marked as an int8 node` (`/blocks/b1_l0/res/res.0/AveragePool`) | In this setting the average pooling seems to have no INT8 kernel, and the node marked INT8 because of the Q/DQ before and after lost its execution candidates (my reading of the log wording) | Excluded the 4 shortcut `Conv` nodes (`res.1` of `b0_l0`, `b1_l0`, `b2_l0`, `b4_l0`) with `--exclude` | Rebuild succeeded (engine `57ca2207bf87`, 5.58 MiB, 334 s) |

- Warning that can be ignored: `Calibrator won't be used in explicit quantization mode` (meaning TensorRT's calibrator is not used because the Q/DQ already carries the scales).
- The "no INT8 kernel" in 3 is my reading of the log wording and was not directly confirmed with a kernel list. It is a mixed structure in which some of the 4 excluded `Conv` nodes run in floating point, and whether this is why INT8 is slower than FP16 was not identified.
- The fixes above are the results for this model, TensorRT 10.3.0, and this device, and are not generalized to other combinations.

**Cause of the INT8 agreement mismatch (4/80 vs 1/80).** `eval_clips.py` counted agreement in two places in different ways. `agreement.csv` used the `argmax` of the logits (the first on a tie), while the top-1 label in `clips.csv` used `argsort(-probs)` (default sort, arbitrary on a tie). The INT8 logits have their maximum tied in every clip (4–39 classes per clip), so the two methods chose different classes. After changing the sort to `kind="stable"` and re-running the 80 clips with the same engine (`57ca2207bf87`), both values became 4/80. A diagnostic line that prints only clips with ties was added, confirming that ties exist in every clip. The 1/80 of the earlier run was the result of labels chosen arbitrarily among ties.

## Appendix C. Notes on principles

### C.0 The grid of number formats

![Grid spacing of FP32, FP16, and INT8](./assets/fig2_grids.png)  

| | FP32 | FP16 | INT8 |
|---|---|---|---|
| Size of one value | 4 bytes | 2 bytes | 1 byte |
| Grid | Differs by value (fine) | Differs by value (constant relative error) | Same over the whole range (scale $s$) |
| What is newly needed | — | None (type cast) | Scale, zero-point, calibration data |
| Main source of error | Almost none | Rounding, overflow | Rounding, range (outliers) |

### C.1 The grid of FP16

Values are divided into power-of-two ranges (0.5–1, 1–2, …, 512–1,024, …), and each range has 1,024 steps made by the 10 mantissa bits. The grid step is the width of the range ÷ 1,024. It is not a decimal-digit range. The following are values checked with NumPy `float16`.

| Range | Grid step | Example (FP32 → FP16) |
|---|---|---|
| 0.5 – 1 | about 0.00049 | 0.7349 → 0.73486 |
| 1 – 2 | about 0.00098 | 1.0004 → 1.0 |
| 512 – 1,024 | 0.5 | 1000.7 → 1000.5 (the nearer grid point, not 1001) |
| 1,024 – 2,048 | 1 | 1500.7 → 1501 |

- 1 sign bit, 5 exponent bits, 10 mantissa bits (FP32 has 1, 8, 23 bits).
- The maximum relative rounding error is about $2^{-11}$ regardless of range (about $2^{-24}$ for FP32).
- The largest representable value is 65,504, and 70,000 becomes infinity.

### C.2 INT8: scale and integer arithmetic

- The grid step is the same over the whole range, and that step is the scale $s$. The formula is in 5.4.
- Example: with $s=0.01$, $x=0.7349$ gives $q=73$, $\hat x=0.73$, and the error is at most $s/2$.
- $s$ is set from the range of the calibration data. If the range is ±12.7, then $s=0.1$ on a 127-step basis, so the maximum error is 0.05 (③ of figure F2).
- The range differs by calibration method. MinMax uses the minimum and maximum as they are, so a single outlier widens the range and makes the grid for the other values coarse. Percentile and Entropy cut the range, giving up the outliers and making the rest fine. This project used only MinMax (5.4).
- A convolution multiplies integers, adds them, and then multiplies by the scales.

$$y\ \approx\ s_w\,s_x\ \sum q_w\,q_x$$

### C.3 Is it split? A contrast with encryption and hashing

| | When the input is larger than the slot | Information |
|---|---|---|
| AES (block cipher) | Processed by splitting into 128-bit blocks | Not lost, recoverable |
| Hash | Processed by splitting into blocks and chaining, giving a fixed-length output | Deliberately discarded |
| FP16, INT8 | Not split; rounded to the nearest grid point, and beyond the range becomes infinity or the limit value | Lost |

There is also a way to divide a number across several slots, but a GPU is built to compute a lot at once in slots of a set width, so fixing the slot and accepting the error is faster.

### C.4 Does the runtime recognize it?

- The QDQ format inserts quantize (Q) and dequantize (DQ) nodes into the graph to mark where it becomes INT8.
- If the executor recognizes a `Q → Conv → DQ` group, it replaces it with a single INT8 kernel and runs it. If it does not, it runs Q and DQ separately. The ONNX Runtime (CUDA) profile in this project was the latter (5.4). The ONNX Runtime documentation also explains that GPU quantization goes through the TensorRT executor (ONNX Runtime, Quantize ONNX Models).
- TensorRT handles a network with Q/DQ as explicit quantization, expects a Q/DQ pair at each input of a quantizable layer, and fuses them with the layer into a quantized layer (NVIDIA, Explicit Quantization). The INT8 engine of this project built successfully, but how it was fused per layer has not been checked yet.
- Version note: the TensorRT description above is for 10.x, which uses precision flags. From 11.0, only strongly typed networks are supported (NVIDIA, Precision Control). We use 10.3.0.
- ONNX Runtime's graph optimization is at its default (all levels) and is applied at session initialization (ONNX Runtime, Graph Optimizations). We did not specify a level separately.
- TensorRT may not produce a bit-identical engine even when rebuilt with the same options (it picks implementations by timing them), so an engine is built once and its hash is recorded (NVIDIA, Precision Control).

| | ONNX Runtime (CUDA) | TensorRT |
|---|---|---|
| Approach | Reads the graph and runs it node by node | Before running, it merges layers, tests kernels, selects precision, and lays out memory to build an engine |
| What was confirmed for this model | All 238 nodes ran on CUDA, 0 memory copies | Engine build completed, 2.76× faster than ONNX FP16 (5.3) |
| What was not confirmed | Why `Conv` is slow | Why it is fast, per-layer precision of the INT8 engine |

## Appendix D. Repository structure and running

```
.
├── backend/              FastAPI, PostgreSQL storage, MQTT reception (mqtt_ingest.py)
├── frontend/             Next.js UI (list, detail, skeleton playback)
├── docker/               Dockerfile
├── docker-compose.yml    Service definitions
├── docker-compose.override.yml   For development (code mount, --reload)
├── mosquitto/            Broker settings (mosquitto.conf)
├── assets/               README figures
├── edge/                 Jetson side: conversion, quantization, evaluation, benchmark scripts, edge_live.py (real time), edge_mqtt.py, edge_sender.py
│   └── results/          Evaluation and benchmark result csv files (windows*.csv, agreement.csv, clips.csv, bench_run_int8/, etc.), conditions.xlsx
└── communication/        Outage test: server_mqtt.py, safetylens_store.py, safetylens_server.py, summarize_outage.py, test_mqtt_logic.py
    └── results/          Records of the outage tests (outage_*.csv, ack_log_*.csv) and the live camera test (edge_cam_run_B.log, live_*.csv, server_recv_log.csv)
```

**Preparation before running.** Create a `.env` file at the repository root and fill in the variables below (it is not included in the repository).

| Variable | Use |
|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | PostgreSQL account and DB name (applied only when the volume is first created; changing them later requires `docker compose down -v`) |
| `POSTGRES_PORT` | PostgreSQL port (default 5432) |
| `WEB_PORT` | Backend port (default 8000) |
| `DATABASE_URL` | Address at which the backend connects to the DB |
| `MQTT_HOST`, `MQTT_PORT` | Broker the backend connects to (`mosquitto`, 1883) |

The same variables are in `.env.example` with empty values.

**Running.** `docker compose up` merges `docker-compose.yml` and `docker-compose.override.yml` (for development: code mount, auto restart). The UI is at `http://localhost:3000` and the backend at `http://localhost:${WEB_PORT:-8000}`. For running the edge side, follow the `edge_live.py` command below.

**Running the evaluation (the model runs on the Jetson, and the decision is made by `final_report.py` reading only csv).**

```
python3 eval_clips.py --clips clips --out eval_final --backends onnx,trt,trt_int8 --engine-int8 <INT8 engine> --windows --win-backend onnx,trt,trt_int8
python3 final_report.py select --windows eval_final/windows_onnx.csv --long eval_long_fp32/windows_long.csv
python3 final_report.py report --theta 0.07 --n 2 --windows onnx=eval_final/windows_onnx.csv trt=eval_final/windows_trt.csv trt_int8=eval_final/windows_trt_int8.csv
python3 edge_live.py --source 0 --backend trt --engine movinet_a0_fp16.engine --theta 0.07 --n 2 --host <broker address> --keep-s 60 --verbose
```

On the server (Mac), I started the broker (Mosquitto) first and then ran `SAFETYLENS_KEEP=0 python3 server_mqtt.py --host localhost --recv-log server_recv_log.csv`. The code defaults of `edge_live.py` are $\theta=0.05$, $N=1$, so the values must be specified as above to get the same rule as the results in the main text. `live_windows.csv` is written on exit (Ctrl+C), and starting anew deletes leftover clips.

**Security notes.**
- The MQTT broker (1883) uses anonymous access and plaintext communication. Use it only inside a home LAN and do not expose it to the internet.
- Make the PostgreSQL port (5432) reachable only from this computer (localhost) (`127.0.0.1:5432:5432`).
- Pin image versions, as in `eclipse-mosquitto:2` and `postgres:13`.

## Appendix E. Diagnosis of exploration clips

Details of the exploration results used in Section 5.5.2 to choose θ·N and control lighting. They were not used in the final evaluation (Section 5.5.3).

**Window evaluation (calibration clips, TensorRT FP16).** If only 8 frames are taken from a whole clip, the short moment in which the flame is visible is buried (`fire_003` had probability 0.001 in the whole-clip decision and at most 0.22–0.45 in the window evaluation). So I computed the probability per window while changing the window length and step, and counted a detection if the probability stays at θ or more for N consecutive windows. The numbers detected among 10 calibration fire clips are as follows, and false detections on 5 controls were 0 for every combination.

| θ | N | 2-s window (0.5-s step) | 1-s window (0.25-s step) |
|---|---|---|---|
| 0.1 | 1 | 6/10 | 9/10 |
| 0.1 | 2 | 3/10 | 5/10 |
| 0.1 | 3 | 1/10 | 3/10 |
| 0.2 | 1 | 3/10 | 6/10 |
| 0.2 | 2 | 2/10 | 2/10 |
| 0.2 | 3 | 1/10 | 1/10 |
| 0.3 | 1 | 2/10 | 2/10 |
| 0.3 | 2 | 0/10 | 2/10 |
| 0.3 | 3 | 0/10 | 0/10 |

The per-window maximum probability with 1-second windows is 0.15–0.67 for 9 of 10 fire clips, 0.001 for 1, and 0.002 or less for the controls. The probabilities themselves are low (only 2 at 0.3 or more), so it is hard to say that the pretrained `lighting fire` class reliably recognizes candle ignition. With only 5 controls, 0 false positives is the result of a small sample. N is a number of windows, so its meaning depends on the setting (N=3 means 3 seconds of persistence in the 2 s/0.5 s setting and 1.5 seconds in the 1 s/0.25 s setting).

**FP32 (ONNX) reference diagnosis (existing 30, 2 s/0.5 s).** The same diagnosis was done with the FP32 output for all 20 fire clips.

- At θ=0.1, N=1, 6/10 in the calibration split and 9/10 in the evaluation split. At N=3, 2/10 in calibration and 4/10 in evaluation. False detections on controls were 0 for every combination, and the control window probabilities were all 0.000, so they cannot be used to choose θ.
- The number of fire clips whose per-clip window maximum probability is 0.1 or more is 15 of 20, 0.2 or more is 9, and 0.3 or more is 4 (`fire_003` 0.446, `005` 0.708, `010` 0.362, `018` 0.762). Those below 0.1 are `001`, `011`, `013`, `017`, `020`.
- The longer the number of windows in a row at θ=0.1 or more (persistence), the more it is detected even at larger N. Of the 20 fire clips, 15 were detected at N=1, 7 at N=2, 6 at N=3, 5 at N=4, and 3 at N=5.
- **No relation to flame size.** The Spearman correlation between the flame size rating I gave each clip (`flame_subj`) and the window maximum probability was 0.08, and with the number of persistence windows −0.06. In this data the hypothesis "the bigger the fire, the better it is detected" is not supported. Recomputing with the 30 clips adding the 100s was also not significant (maximum probability 0.20, p=0.29; persistence windows 0.13, p=0.48). The correlation between persistence windows and maximum probability (0.83) arises structurally (a higher maximum probability makes it easier to exceed θ consecutively), so it is not independent evidence.
- **A relation with lighting was seen, but there is confounding.** Persistence of 2 or more was 7 of 12 under the stand lamp and 0 of 8 under room lighting (Fisher exact test p=0.015), and persistence of 3 or more was 6/12 vs 0/8 (p=0.042). But filming ran in blocks (001–003 room, 004–010 stand, 011–015 room, 016–020 stand), so lighting overlaps with changes in filming time and ignition method. I do not assert that it is due to lighting.
- For ordinary candle ignition without a flame (`fire_015`), the per-window maximum probability stayed at 0.186.


**Exploration clips (100s).** After the diagnosis of the existing clips, I newly filmed 10 fire clips and 10 controls with changed input conditions (lighting, composition, etc.). It corresponds to a first attempt at improvement on the input side (FP32, 2 s/0.5 s).

| Set | Fire clips | Median of window maximum probability | ≥0.1 | ≥0.2 | ≥0.3 | 2 or more consecutive windows at θ=0.1 | False detections on controls |
|---|---|---|---|---|---|---|---|
| Fire in the existing 30 | 20 | 0.183 | 15 | 9 | 4 | 7 | 0/10 |
| Exploration 100s | 10 | 0.168 | 8 | 4 | 2 | 2 | 0/10 (max 0.001) |

- **Changing the input conditions did not improve detection.** Detection with 2 or more consecutive windows was 2 of the new 10 and 7 of the existing 20, and the difference was not significant (Fisher p=0.67). Clips with a maximum probability below 0.1 are `fire_101` (0.001) and `fire_109` (0.089).
- **A relation with lighting was seen, but it has not been confirmed.** Over all 30, with θ=0.1, 2 or more consecutive windows were 9 of 17 under the stand lamp and 0 of 13 under room lighting (Fisher p=0.003), 3 or more windows were 7/17 vs 0/13 (p=0.010), and a maximum probability of 0.2 or more was 10/17 vs 3/13 (p=0.07). But this hypothesis was formed after looking at the existing data, so the 100s are not an independent confirmation. Looking at the 100s alone (filming order mixed), it was 2 of 5 under the stand lamp and 0 of 5 under room lighting, the same direction but weak evidence (p=0.44). The 3 colored candles (`102`, `107`, `110`) were all under the stand lamp, so candle color and lighting cannot be separated. The explanation that flame contrast is greater on the brighter side is a guess and was not checked.
- **Room lighting is excluded from the final evaluation scope.** For the reasons above, the final set is filmed only under the stand lamp. However, detection also appeared under room lighting at the lower θ below, so I do not write that room lighting cannot catch it, but "was not covered in this evaluation".

- Looking at it exploratorily (all 30, θ=0.05, N=1), it was 17/17 under the stand lamp and 10/13 under room lighting, and at N=2 it was 14/17 vs 1/13. It is a post-hoc analysis with a small sample, so it is not used as a basis for judgment.

![Window maximum probability of the 50 fire clips](./assets/fig11_explore_max_p.png)  

## References

- EDPB, *Guidelines 3/2019 on processing of personal data through video devices*, v2.0 (2020)
- Regulation (EU) 2016/679 (GDPR), Art. 5, 25, 32
- Moon et al., *Anonymization for Skeleton Action Recognition*, arXiv:2111.15129
- Kondratyuk et al., *MoViNet: Mobile Video Networks for Efficient Video Recognition*, CVPR 2021
- Reddi et al., *MLPerf Inference Benchmark*, arXiv:1911.02549
- Google, MediaPipe Pose
- Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*, ACM Computing Surveys 23(1), 5–48 (1991)
- IEEE 754-2008 binary16 (FP16): 5 exponent bits, 10 mantissa bits (11 bits of precision), maximum 65,504. Summarized in Wikipedia, *Half-precision floating-point format*
- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018, arXiv:1712.05877
- Wu et al., *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*, arXiv:2004.09602
- Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference*, arXiv:2103.13630
- ONNX Runtime documentation: *Graph Optimizations*, *Quantize ONNX Models*, *Create Float16 and Mixed Precision Models* (onnxruntime.ai/docs/performance/model-optimizations/)
- NVIDIA TensorRT documentation: *Precision Control*, *Working with Quantized Types*, *Explicit Quantization*, *Layer Fusion Catalog* (docs.nvidia.com/deeplearning/tensorrt/). The documentation differs by version, and we use 10.3.0

## Authorship and AI use

This project was carried out in conversation with an AI assistant (Claude). There is one approach throughout. **I asked questions, the AI presented possibilities and options, and I decided the direction, depth, and scope among them and brought it to a close.** Cutting things off at a reasonable point so as not to get lost was my job. The choices below were not decided for me by the AI but by me, and they would have been different if I had left them to the AI. For example, if the AI had designed from the choice of device, it would have picked a chip better suited to quantization, and if the AI had set the filming conditions, the approach of building the reference on the motion of turning a fire on and off would not have come up.

**What I decided**

- **Planning:** From the time I bought the edge device, I decided the structure "do not send the original video out of the edge, and send only the necessary information over local communication" and the direction of reducing the edge load with quantization, and had it implemented.
- **Including real operation:** A measurement-only plan was also possible, but I decided to go as far as a system that actually runs on a live stream. I carried out this live test myself. Showing events on the web UI in real time was also my idea from the start. The AI suggested going deeper into the research side, and I pulled it toward having them appear on the web in real time. However, the web UI is not yet connected to live reception and works only with mock data (Section 6).
- **Scope of comparison:** Many engines could have been compared, but I limited it to the FP16 comparison between ONNX Runtime and TensorRT, and the comparison of TensorRT FP16 and INT8.
- **Data:** I completed the experiment by dividing it into stages: exploration (000s), tuning (100s), and final evaluation (200s). I filmed it myself with a filming condition table that the AI arranged so conditions do not overlap, fixed lighting to a single stand lamp, and did not cover room lights. To see whether a lit fire and the lighter-ignition motion are related to false detections, I also decided the lighting conditions and the nature of the five-minute negative videos myself, and I did the data cleaning myself.
- **End of the first stage:** Extensions such as object detection and fusion are placed only in the limitations, and I decided not to do them in either the first or second stage.
- **Second-stage direction:** I settled on "why does INT8 drop". The AI presented possible causes and measurement methods, and I read them and chose what to do.
- I did the data filming and the Jetson measurement runs myself.

**What the AI did**

- Code for the conversion, evaluation, MQTT, and detection scripts
- Graphs and tables
- Analysis of measurement data and statistical calculations
- Explanations of options, possible causes, and measurement methods in response to my questions
- The README draft

**Verification**

- The numbers were taken from logs that I ran, and I repeated the process of checking the AI's analysis and sentences against my observations and the original results, pointing out mistakes and fixing them.
- Things I could not confirm (why INT8 is slow, why the INT8 logits tie) are marked, not hidden. The mismatch in the INT8 agreement, which split into 4/80 and 1/80, I left marked, re-ran, found the cause (the sorting method on ties), and fixed it (Appendix B).
