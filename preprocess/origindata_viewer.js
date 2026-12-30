"use strict";

const data = JSON.parse(document.getElementById("viewer-data").textContent);
const app = document.getElementById("app");
const last = data.time.length - 1;

function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function makeMediaUrl(index) {
    const node = document.getElementById("media-" + index);
    const encoded = node.textContent;
    const parts = [];
    for (let start = 0; start < encoded.length; start += 262144) {
        const chunk = atob(encoded.slice(start, start + 262144));
        parts.push(Uint8Array.from(chunk, char => char.charCodeAt(0)));
    }
    node.remove();
    return URL.createObjectURL(new Blob(parts, {type: "video/mp4"}));
}

function frameAt(time) {
    let low = 0;
    let high = last;
    while (low < high) {
        const mid = (low + high) >> 1;
        if (data.time[mid] < time) low = mid + 1;
        else high = mid;
    }
    return low > 0 && time - data.time[low - 1] < data.time[low] - time ? low - 1 : low;
}

class VideoPanel {
    constructor(info, index, row) {
        this.view = element("figure", null, "video-panel");
        this.view.dataset.media = info.name;
        const caption = element("figcaption", info.title);
        const stage = element("div", null, "video-stage");
        this.canvas = element("canvas");
        this.canvas.hidden = true;
        this.message = element("div", info.available ? "正在载入视频…" : "缺少 " + info.name, "video-message");
        stage.append(this.canvas, this.message);
        this.view.append(caption, stage);
        row.append(this.view);
        if (!info.available) return;
        this.video = element("video", null, "video-decoder");
        this.video.muted = true;
        this.video.playsInline = true;
        this.video.preload = "auto";
        this.video.setAttribute("aria-hidden", "true");
        stage.append(this.video);
        this.presented = NaN;
        this.video.addEventListener("error", () => {
            this.error = "浏览器无法解码 " + info.name;
            this.wake?.();
        });
        for (const name of ["loadeddata", "seeked"]) {
            this.video.addEventListener(name, () => this.wake?.());
        }
        if (!this.video.requestVideoFrameCallback) {
            this.error = "当前浏览器无法验证呈现帧，请使用新版 Edge 或 Chrome";
            return;
        }
        const watch = (_, frame) => {
            this.presented = frame.mediaTime;
            this.wake?.();
            this.video.requestVideoFrameCallback(watch);
        };
        this.video.requestVideoFrameCallback(watch);
        try {
            this.url = makeMediaUrl(index);
            this.video.src = this.url;
        } catch (error) {
            this.error = "无法打开内嵌视频 " + info.name;
        }
    }

    waitFor(test, signal) {
        return new Promise(resolve => {
            let timer;
            const finish = result => {
                clearTimeout(timer);
                this.wake = null;
                signal.removeEventListener("abort", abort);
                resolve(result);
            };
            const abort = () => finish(false);
            this.wake = () => {
                if (this.error || signal.aborted) finish(false);
                else if (test()) finish(true);
            };
            signal.addEventListener("abort", abort, {once: true});
            timer = setTimeout(() => finish(false), 4000);
            this.wake();
        });
    }

    async prepare(index, signal) {
        if (!this.video) return {error: this.message.textContent};
        if (!await this.waitFor(() => this.video.readyState >= 2, signal)) {
            return {error: this.error || "视频载入超时"};
        }
        const pts = data.time[index];
        const gap = index < last ? data.time[index + 1] - pts : index > 0 ? pts - data.time[index - 1] : 0.033;
        const matches = () => !this.video.seeking && Number.isFinite(this.presented)
            && frameAt(this.presented) === index && Math.abs(this.presented - pts) < Math.min(0.002, gap / 3);
        if (!matches()) {
            // A nonzero offset puts the seek inside the frame rather than on a rounded PTS boundary.
            this.video.currentTime = Math.max(0, Math.min(pts + Math.min(gap / 4, 0.005), this.video.duration - 0.000001));
        }
        if (await this.waitFor(matches, signal)) return {frame: index};
        return {error: this.error || "第 " + index + " 帧尚未确认"};
    }

    commit(result) {
        this.canvas.hidden = result.frame === undefined;
        this.message.hidden = !this.canvas.hidden;
        if (this.canvas.hidden) {
            delete this.view.dataset.frame;
            this.message.textContent = result.error;
            return;
        }
        const width = Math.min(this.video.videoWidth, 960);
        const height = Math.round(width * this.video.videoHeight / this.video.videoWidth);
        if (this.canvas.width !== width) this.canvas.width = width;
        if (this.canvas.height !== height) this.canvas.height = height;
        this.canvas.getContext("2d").drawImage(this.video, 0, 0, width, height);
        this.view.dataset.frame = result.frame;
    }
}

const header = element("header", null, "header");
const heading = element("h1", "双手与夹爪对比");
const subtitle = element("p", "片段 " + data.episode + (data.tasks.length ? "　" + data.tasks.join(" · ") : ""));
const mode = {fusion: "融合方向", original: "原始方向"}[data.gripperMode] ?? data.gripperMode;
const viewNote = element("p", "夹爪模式 " + mode + " · 视频为头戴相机视角，三维图为 SLAM 世界视角");
header.append(heading, subtitle, viewNote);
const toolbar = element("div", null, "toolbar");
const play = element("button", "播放");
const previous = element("button", "上一帧");
const next = element("button", "下一帧");
const slider = element("input");
Object.assign(slider, {type: "range", min: 0, max: last, value: 0, step: 1});
slider.setAttribute("aria-label", "帧");
const speed = element("select");
speed.setAttribute("aria-label", "播放速度");
for (const [value, label] of [[0.25, "0.25×"], [0.5, "0.5×"], [1, "1×"]]) {
    const option = element("option", label);
    option.value = value;
    speed.append(option);
}
speed.value = 1;
const frameLabel = element("output");
const pendingLabel = element("span", null, "pending");
pendingLabel.setAttribute("role", "status");
toolbar.append(play, previous, next, slider, frameLabel, speed, pendingLabel);

const status = element("div", null, "status");
function statusItem(title) {
    const group = element("div");
    const value = element("span");
    group.append(element("strong", title), value);
    status.append(group);
    return value;
}
const openingLabel = statusItem("开合");
const forceLabel = statusItem("指尖力");
const qualityLabel = statusItem("姿态与进入当前帧的动作");
const languageLabel = statusItem("语言");
const row = element("section", null, "video-row");
row.classList.toggle("single-video", data.media.length === 1);
row.setAttribute("aria-label", data.media.length === 1 ? "原始视频" : "三路视频");
const panels = data.media.map((info, index) => new VideoPanel(info, index, row));
const world = element("section", null, "world");
world.setAttribute("aria-label", "世界坐标三维对比");
const plot = element("div", null, "plot");
world.append(plot);
app.append(header, toolbar, status, row, world);

function coordinates(frame) {
    return Object.fromEntries(["x", "y", "z"].map((key, axis) =>
        [key, data.series.map(series => series[frame].map(point => point[axis]))]));
}

const camera = {eye: {x: 1.45, y: 1.55, z: 1.25}};
function sceneOptions(segment) {
    const bounds = data.bounds[segment];
    const axes = Object.fromEntries(["x", "y", "z"].map((axis, i) =>
        [axis + "axis", {title: axis.toUpperCase() + " (m)", range: bounds[i], autorange: false,
                        backgroundcolor: "#f6f8fa", gridcolor: "#d9e0e7", zerolinecolor: "#aab7c2"}]));
    return {...axes, aspectmode: "cube", camera: {...camera}, dragmode: "orbit", uirevision: "world"};
}

const narrow = window.matchMedia("(max-width: 760px)");
function placement() {
    const stacked = narrow.matches;
    world.classList.toggle("stacked", stacked);
    return {
        "scene.domain": stacked ? {x: [0, 1], y: [0.51, 0.94]} : {x: [0, 0.49], y: [0, 0.94]},
        "scene2.domain": stacked ? {x: [0, 1], y: [0, 0.43]} : {x: [0.51, 1], y: [0, 0.94]},
        annotations: [
            {text: "人手三维骨架", x: stacked ? 0.5 : 0.245, y: 0.995},
            {text: "虚拟二指夹爪回放", x: stacked ? 0.5 : 0.755, y: stacked ? 0.49 : 0.995},
        ].map(item => ({...item, xref: "paper", yref: "paper", xanchor: "center", showarrow: false,
                         font: {size: 15, color: "#263745"}})),
    };
}

let playing = false;
let current = -1;
let desired = 0;
let plottedSegment = data.worldSegment[0];
let queued = false;
let rendering = false;
let renderAbort;
let timer;

const number = (value, digits) => value == null ? "—" : value.toFixed(digits);

function showStatus(i) {
    const side = ["左", "右"];
    frameLabel.textContent = i + " / " + last + " 帧 · 源帧 " + data.sourceFrame[i]
        + " · " + data.time[i].toFixed(3) + " s · SLAM 段 " + data.worldSegment[i];
    openingLabel.textContent = side.map((label, j) => label + " " + number(data.opening[i][j], 3)).join("　");
    const fingers = ["左拇指", "左食指", "右拇指", "右食指"];
    forceLabel.textContent = fingers.map((label, j) =>
        label + " " + number(data.force[i][j], 1) + (data.force[i][j] == null ? "" : " mN")
            + (data.forceValid[i][j] ? "" : "（无效）")).join("　");
    const quality = side.map((label, j) => {
        const action = i === 0 ? "" : "，动作" + (data.actionValid[i][j] ? "有效" : "无效");
        const modes = ["留空", "可靠投影", "近似三维投影", "近似二维绘制"];
        const projection = data.projectionMode ? "，" + (modes[data.projectionMode[i][j]] || "未知")
            : (data.projectionValid ? "，投影" + (data.projectionValid[i][j] ? "有效" : "无效") : "");
        const inpaint = data.inpaintValidBySide ? "，" + (data.inpaintValidBySide[i][j] ? "已修补" : "未修补") : "";
        const sources = ["", "全图检测", "局部检测", "标定投影", "邻帧配准", "插值配准",
                         "RGB 二维点", "供方二维点", "局部掌点"];
        const failures = ["", "源手缺失", "姿态无效", "缺少二维参考", "可用点不足",
                          "指尖不可见", "配准未通过", "线框出画", "投影异常"];
        const source = sources[data.projectionSource?.[i][j]];
        const reason = failures[data.projectionFailure?.[i][j]];
        return label + "姿态" + (data.poseValid[i][j] ? "有效" : "无效") + action + projection
            + (source ? "（" + source + "）" : "") + (reason ? "，直接投影受限于" + reason : "") + inpaint
            + (data.restarts[i][j] ? "，回放重新起步" : "");
    });
    if (data.inpaintValid && !data.inpaintValidBySide) {
        quality.push("去手" + (data.inpaintValid[i] ? "有效" : "无效"));
    }
    if (i > 0 && data.worldSegment[i] !== data.worldSegment[i - 1]) {
        quality.push("SLAM 坐标段切换");
    }
    qualityLabel.textContent = quality.join("　");
    languageLabel.textContent = (data.language[i] || []).filter(entry => entry && entry.content).map(entry =>
        (entry.style === "subtask" ? "子任务 " : entry.style === "atomic_action" ? "原子动作 " : "")
        + entry.content).join(" · ") || "—";
}

function stop() {
    playing = false;
    clearTimeout(timer);
    play.textContent = "播放";
}

function schedule(latency = 0) {
    clearTimeout(timer);
    if (!playing) return;
    if (current >= last) {
        stop();
        return;
    }
    if (current < 0) return;
    const delay = (data.time[current + 1] - data.time[current]) * 1000 / Number(speed.value);
    timer = setTimeout(() => request(current + 1), Math.max(0, delay - latency));
}

function request(index) {
    desired = Math.max(0, Math.min(index, last));
    slider.value = desired;
    pendingLabel.textContent = desired === current ? "" : "定位第 " + desired + " 帧…";
    queued = true;
    renderAbort?.abort();
    if (!rendering) void drain();
}

async function drain() {
    rendering = true;
    try {
        while (queued) {
            queued = false;
            const frame = desired;
            const start = performance.now();
            renderAbort = new AbortController();
            const {signal} = renderAbort;
            const videoFrames = await Promise.all(panels.map(panel => panel.prepare(frame, signal)));
            if (signal.aborted) continue;
            // Avoid showing a newer plot beside the previous video while Plotly commits.
            plot.style.visibility = "hidden";
            const segment = data.worldSegment[frame];
            const ranges = {};
            if (segment !== plottedSegment) {
                for (const scene of ["scene", "scene2"]) {
                    for (const [axis, i] of [["x", 0], ["y", 1], ["z", 2]]) {
                        ranges[scene + "." + axis + "axis.range"] = data.bounds[segment][i];
                    }
                }
            }
            await Plotly.update(plot, coordinates(frame), ranges);
            plottedSegment = segment;
            if (signal.aborted) continue;
            videoFrames.forEach((result, index) => panels[index].commit(result));
            current = frame;
            app.dataset.frame = frame;
            showStatus(frame);
            plot.style.visibility = "";
            pendingLabel.textContent = "";
            schedule(performance.now() - start);
        }
    } catch (error) {
        stop();
        pendingLabel.textContent = "无法显示当前帧：" + error.message;
    } finally {
        rendering = false;
        renderAbort = null;
    }
}

function seek(frame) {
    stop();
    request(frame);
}

function coupleCameras() {
    let shared = camera;
    let syncing = false;
    let latest;
    async function mirror(nextCamera, targets) {
        shared = nextCamera;
        latest = {nextCamera, targets};
        if (syncing) return;
        syncing = true;
        try {
            while (latest) {
                const {nextCamera, targets} = latest;
                latest = null;
                await Plotly.relayout(plot, Object.fromEntries(targets.map(scene => [scene + ".camera", nextCamera])));
            }
        } finally {
            syncing = false;
        }
    }
    plot.on("plotly_relayout", update => {
        if (syncing) return;
        const changed = ["scene", "scene2"].find(scene => Object.keys(update).some(key =>
            key === scene + ".camera" || key.startsWith(scene + ".camera.")));
        if (!changed) return;
        const nextCamera = update[changed + ".camera"] || plot.layout[changed].camera;
        if (nextCamera) void mirror(nextCamera, [changed === "scene" ? "scene2" : "scene"]);
    });
    plot.addEventListener("wheel", event => {
        if (!(event.target instanceof HTMLCanvasElement) || !event.deltaY) return;
        event.preventDefault();
        const {x, y, z} = shared.eye;
        const distance = Math.hypot(x, y, z);
        const direction = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;
        const scale = Math.min(8, Math.max(0.4, distance * Math.exp(direction * 0.0015))) / distance;
        void mirror({...shared, eye: {x: x * scale, y: y * scale, z: z * scale}}, ["scene", "scene2"]);
    }, {passive: false});
}

async function init() {
    const positions = placement();
    const traceData = data.traces.map(({scene, name, color, dash}) => ({
        scene, name, type: "scatter3d", mode: "lines+markers", x: [], y: [], z: [],
        line: {color, dash, width: 5}, marker: {color, size: 3}, hoverinfo: "name",
    }));
    const layout = {
        scene: {...sceneOptions(plottedSegment), domain: positions["scene.domain"]},
        scene2: {...sceneOptions(plottedSegment), domain: positions["scene2.domain"]},
        annotations: positions.annotations, showlegend: false, autosize: true, margin: {l: 0, r: 0, b: 0, t: 0},
        paper_bgcolor: "#fff", uirevision: "origindata",
    };
    await Plotly.newPlot(plot, traceData, layout, {displaylogo: false, responsive: true, scrollZoom: false});
    coupleCameras();
    narrow.addEventListener("change", async () => {
        await Plotly.relayout(plot, placement());
        await Plotly.Plots.resize(plot);
    });
    play.addEventListener("click", () => {
        if (playing) {
            stop();
            if (current >= 0 && desired !== current) request(current);
        } else {
            playing = true;
            play.textContent = "暂停";
            if (current < 0 || current === last) request(0);
            else if (!rendering) schedule();
        }
    });
    previous.addEventListener("click", () => seek(desired - 1));
    next.addEventListener("click", () => seek(desired + 1));
    slider.addEventListener("input", () => seek(Number(slider.value)));
    speed.addEventListener("change", () => { if (!rendering) schedule(); });
    window.addEventListener("pagehide", () => panels.forEach(panel => {
        if (panel.url) URL.revokeObjectURL(panel.url);
    }));
    request(0);
}

init().catch(error => { pendingLabel.textContent = "三维视图启动失败：" + error.message; });

