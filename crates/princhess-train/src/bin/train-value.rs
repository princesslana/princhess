use std::fs::{self, File};
use std::io::{self, Write};
use std::ops::AddAssign;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use chrono::Utc;
use toml::{Table, Value};

use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::Color;
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::Frame;
use scc::{Guard, Queue};

use princhess::engine::SCALE;
use princhess::state::State;
use princhess_train::args::Args;
use princhess_train::checkpoint;
use princhess_train::data::{self, TrainingData, ValuePosition};
use princhess_train::neural::{
    AdamWOptimizer, AsParams, FeedForwardNetwork, LRScheduler, OutputLayer,
    PolynomialWarmupDecayLRScheduler, Vector,
};
use princhess_train::system;
use princhess_train::tui;
use princhess_train::value::ValueNetwork;

const BATCHES_PER_SUPER_BATCH: usize = 6_104;
const TOTAL_SUPER_BATCHES: usize = 130;
const BATCH_SIZE: usize = 16384;

const TUI_TOTAL_HEIGHT: u16 = 28;
const SAMPLE_INTERVAL_SECS: u64 = 5;
const MAX_RATE_SAMPLES: usize = 512;
const MAX_LR_SAMPLES: usize = 512;
const LR_SAMPLES_PER_SUPER_BATCH: usize = 5;

const LEARNING_RATE: f32 = 0.001;
const WEIGHT_DECAY: f32 = 0.01;
const WDL_WEIGHT: f32 = 0.5;

const SAVE_EVERY_N_SUPER_BATCHES: usize = 10;

const _BUFFER_SIZE_CHECK: () = assert!(ValuePosition::BUFFER_COUNT.is_multiple_of(BATCH_SIZE));

#[derive(Debug, Default, Clone, Copy)]
struct BatchMetrics {
    loss: f32,
    processed_count: usize,
}

impl AddAssign for BatchMetrics {
    fn add_assign(&mut self, rhs: Self) {
        self.loss += rhs.loss;
        self.processed_count += rhs.processed_count;
    }
}

#[derive(Clone)]
struct TrainingConfig {
    input_file: String,
    network_info: String,
    data_positions: usize,
    threads: usize,
}

struct TrainingStats {
    start_time: Instant,
    resumed_from_super_batch: AtomicUsize,
    current_super_batch: AtomicUsize,
    current_batch_in_super: AtomicUsize,
    total_positions_processed: AtomicU64,

    // Current super batch running metrics (quantized by SCALE for atomic accumulation)
    current_loss_sum: AtomicI64, // loss * SCALE
    current_count: AtomicUsize,

    // History queues for charting (updated at end of each super batch, single-threaded)
    loss_history: Queue<f32>,

    // Best metrics (updated at end of super batch, single-threaded, stored as quantized i64)
    best_loss: AtomicI64, // loss * SCALE
    best_loss_sb: AtomicUsize,
    prev_loss: AtomicI64, // loss * SCALE

    // Rate tracking
    recent_rates: Queue<u64>,
    last_sample_positions: AtomicU64,

    // Learning rate tracking
    current_lr: AtomicU32, // stored as f32.to_bits()
    lr_history: Queue<f32>,

    // File read progress (positions consumed from current pass through the file)
    positions_consumed: AtomicU64,

    last_saved_net: Mutex<Option<String>>,
}

impl TrainingStats {
    fn new(start_time: Instant) -> Self {
        Self {
            start_time,
            resumed_from_super_batch: AtomicUsize::new(0),
            current_super_batch: AtomicUsize::new(0),
            current_batch_in_super: AtomicUsize::new(0),
            total_positions_processed: AtomicU64::new(0),
            current_loss_sum: AtomicI64::new(0),
            current_count: AtomicUsize::new(0),
            loss_history: Queue::default(),
            best_loss: AtomicI64::new(i64::MAX),
            best_loss_sb: AtomicUsize::new(0),
            prev_loss: AtomicI64::new(0),
            recent_rates: Queue::default(),
            last_sample_positions: AtomicU64::new(0),
            current_lr: AtomicU32::new(0),
            lr_history: Queue::default(),
            positions_consumed: AtomicU64::new(0),
            last_saved_net: Mutex::new(None),
        }
    }

    fn record_batch(&self, metrics: BatchMetrics) {
        let loss_scaled = (metrics.loss * SCALE) as i64;

        self.current_loss_sum
            .fetch_add(loss_scaled, Ordering::Relaxed);
        self.current_count
            .fetch_add(metrics.processed_count, Ordering::Relaxed);
        self.total_positions_processed
            .fetch_add(metrics.processed_count as u64, Ordering::Relaxed);
        self.current_batch_in_super.fetch_add(1, Ordering::Relaxed);
    }

    fn finish_super_batch(&self) {
        let sb_num = self.current_super_batch.load(Ordering::Relaxed);
        let is_final_batch = sb_num + 1 >= TOTAL_SUPER_BATCHES;

        let (loss_sum_scaled, count) = if is_final_batch {
            (
                self.current_loss_sum.load(Ordering::Relaxed),
                self.current_count.load(Ordering::Relaxed),
            )
        } else {
            (
                self.current_loss_sum.swap(0, Ordering::Relaxed),
                self.current_count.swap(0, Ordering::Relaxed),
            )
        };

        if count > 0 {
            let avg_loss = loss_sum_scaled as f32 / SCALE / count as f32;

            self.loss_history.push(avg_loss);

            let avg_loss_scaled = (avg_loss * SCALE) as i64;
            self.prev_loss.store(avg_loss_scaled, Ordering::Relaxed);

            let best_loss_scaled = self.best_loss.load(Ordering::Relaxed);
            if avg_loss_scaled < best_loss_scaled {
                self.best_loss.store(avg_loss_scaled, Ordering::Relaxed);
                self.best_loss_sb.store(sb_num, Ordering::Relaxed);
            }
        }

        self.current_super_batch.fetch_add(1, Ordering::Relaxed);
        if !is_final_batch {
            self.current_batch_in_super.store(0, Ordering::Relaxed);
        }
    }

    fn write_checkpoint_state(&self, header: &mut Table) {
        let guard = Guard::new();
        let floats = |q: &Queue<f32>| Value::Array(q.iter(&guard).map(|&v| v.into()).collect());

        let super_batch = self.current_super_batch.load(Ordering::Relaxed);
        let positions = self.positions_consumed.load(Ordering::Relaxed);
        header.insert("super_batch".into(), int(super_batch));
        header.insert("positions_consumed".into(), int(positions as usize));
        header.insert("loss_history".into(), floats(&self.loss_history));
        header.insert("lr_history".into(), floats(&self.lr_history));
        header.insert(
            "best_loss".into(),
            Value::Integer(self.best_loss.load(Ordering::Relaxed)),
        );
        header.insert(
            "best_loss_sb".into(),
            int(self.best_loss_sb.load(Ordering::Relaxed)),
        );
        header.insert(
            "prev_loss".into(),
            Value::Integer(self.prev_loss.load(Ordering::Relaxed)),
        );
        if let Some(net) = self.last_saved_net.lock().unwrap().as_ref() {
            header.insert("last_saved_net".into(), net.clone().into());
        }
    }

    fn restore_checkpoint_state(&self, header: &Table) {
        let super_batch = header_int(header, "super_batch") as usize;
        self.resumed_from_super_batch
            .store(super_batch, Ordering::Relaxed);
        self.current_super_batch
            .store(super_batch, Ordering::Relaxed);
        self.positions_consumed.store(
            header_int(header, "positions_consumed") as u64,
            Ordering::Relaxed,
        );
        for loss in header_floats(header, "loss_history") {
            self.loss_history.push(loss);
        }
        for lr in header_floats(header, "lr_history") {
            self.lr_history.push(lr);
        }
        self.best_loss
            .store(header_int(header, "best_loss"), Ordering::Relaxed);
        self.best_loss_sb.store(
            header_int(header, "best_loss_sb") as usize,
            Ordering::Relaxed,
        );
        self.prev_loss
            .store(header_int(header, "prev_loss"), Ordering::Relaxed);
        *self.last_saved_net.lock().unwrap() = header
            .get("last_saved_net")
            .and_then(Value::as_str)
            .map(String::from);
    }

    fn get_prev_loss(&self) -> f32 {
        self.prev_loss.load(Ordering::Relaxed) as f32 / SCALE
    }

    fn get_current_avg_loss(&self) -> f32 {
        let loss_sum_scaled = self.current_loss_sum.load(Ordering::Relaxed);
        let count = self.current_count.load(Ordering::Relaxed);

        if count > 0 {
            loss_sum_scaled as f32 / SCALE / count as f32
        } else {
            0.0
        }
    }
}

fn main() {
    let mut args = Args::from_env();
    let threads = args
        .flag("-t", "--threads")
        .unwrap_or_else(|| system::default_thread_count(false)) as usize;

    assert!(
        threads > 0,
        "Thread count must be at least 1, got {threads}"
    );

    let resume: Option<String> = args.flag("-r", "--resume");
    let input = args.expect("input file");

    assert!(
        data::is_value_file(Path::new(&input)),
        "{input} is not a value-format file (no .value in its name); convert it with data-shuffle --output value"
    );

    let checkpoint = resume.map(|path| {
        assert!(
            checkpoint::is_checkpoint_file(Path::new(&path)),
            "{path} is not a checkpoint file (no .checkpoint extension)"
        );
        checkpoint::load(Path::new(&path))
            .unwrap_or_else(|e| panic!("Failed to load checkpoint {path}: {e}"))
    });

    let start_position = checkpoint
        .as_ref()
        .map_or(0, |c| header_int(&c.header, "positions_consumed") as u64);
    let data = TrainingData::<ValuePosition>::starting_at(&input, start_position);

    let mut network = ValueNetwork::random();

    let config = TrainingConfig {
        input_file: input.clone(),
        network_info: format!("{network}"),
        data_positions: data.positions(),
        threads,
    };

    let total_steps = (TOTAL_SUPER_BATCHES * BATCHES_PER_SUPER_BATCH) as u32;

    let scheduler = PolynomialWarmupDecayLRScheduler::linear(LEARNING_RATE, 0.05, total_steps);
    let mut optimizer = AdamWOptimizer::new(&*network, scheduler).weight_decay(WEIGHT_DECAY);

    let stats = TrainingStats::new(Instant::now());

    let timestamp = if let Some(checkpoint) = &checkpoint {
        check_run_identity(&checkpoint.header, &config);
        let [params, momentum, velocity] = &checkpoint.blocks[..] else {
            panic!(
                "Checkpoint has {} blocks, expected 3",
                checkpoint.blocks.len()
            );
        };
        network.params_mut().copy_from_slice(params);
        optimizer.restore(
            momentum,
            velocity,
            header_int(&checkpoint.header, "step") as u32,
        );
        stats.restore_checkpoint_state(&checkpoint.header);
        header_str(&checkpoint.header, "timestamp")
    } else {
        Utc::now().format("%Y%m%d-%H%M").to_string()
    };
    stats
        .current_lr
        .store(optimizer.get_learning_rate().to_bits(), Ordering::Relaxed);
    drop(checkpoint);

    run_training_loop(network, optimizer, config, data, stats, &timestamp);
}

fn run_training_loop<S: LRScheduler>(
    mut network: Box<ValueNetwork>,
    mut optimizer: AdamWOptimizer<ValueNetwork, S>,
    config: TrainingConfig,
    mut data: TrainingData<ValuePosition>,
    stats: TrainingStats,
    timestamp: &str,
) {
    let start_super_batch = stats.current_super_batch.load(Ordering::Relaxed);
    let checkpoint_path = format!("nets/value-{timestamp}.checkpoint");

    let stats = Arc::new(stats);
    let stop_signal = Arc::new(AtomicBool::new(false));

    // Spawn TUI update thread
    let stats_clone = Arc::clone(&stats);
    let stop_clone = Arc::clone(&stop_signal);
    let config_clone = config.clone();
    let tui_thread = thread::spawn(move || {
        if let Err(e) = run_tui(&stats_clone, stop_clone.clone(), config_clone) {
            eprintln!("TUI failed: {e}");
            stop_clone.store(true, Ordering::Relaxed);
        }
    });

    // Training loop
    for sb in start_super_batch..TOTAL_SUPER_BATCHES {
        if stop_signal.load(Ordering::Relaxed) {
            break;
        }

        train_super_batch(&mut network, &mut optimizer, &config, &stats, &mut data);

        stats.finish_super_batch();

        // Save network periodically
        if sb == 0 || (sb + 1) % SAVE_EVERY_N_SUPER_BATCHES == 0 || sb + 1 == TOTAL_SUPER_BATCHES {
            let dir_name = format!("nets/value-{timestamp}-sb{:03}", sb + 1);
            // A resumed run may redo a super batch whose network was already saved.
            fs::create_dir_all(&dir_name).expect("Failed to create network save directory");
            let dir = Path::new(&dir_name);
            network.to_boxed_and_quantized().save_to_bin(dir);
            write_training_toml(dir, sb + 1, &stats, &config);

            *stats.last_saved_net.lock().unwrap() = Some(dir_name);
        }

        if sb + 1 < TOTAL_SUPER_BATCHES {
            save_checkpoint(
                Path::new(&checkpoint_path),
                &network,
                &optimizer,
                &stats,
                &config,
                timestamp,
            );
        }
    }

    if stats.current_super_batch.load(Ordering::Relaxed) >= TOTAL_SUPER_BATCHES {
        let _ = fs::remove_file(&checkpoint_path);
    }

    // Give TUI time to render final state before stopping
    thread::sleep(Duration::from_millis(200));

    // Cleanup TUI
    stop_signal.store(true, Ordering::Relaxed);
    tui_thread.join().unwrap();
}

fn save_checkpoint<S: LRScheduler>(
    path: &Path,
    network: &ValueNetwork,
    optimizer: &AdamWOptimizer<ValueNetwork, S>,
    stats: &TrainingStats,
    config: &TrainingConfig,
    timestamp: &str,
) {
    let mut header = run_identity(config);
    header.insert("timestamp".into(), timestamp.into());
    header.insert("input_file".into(), config.input_file.clone().into());
    header.insert("step".into(), int(optimizer.get_step() as usize));
    stats.write_checkpoint_state(&mut header);

    checkpoint::save(
        path,
        &header,
        &[network.params(), optimizer.momentum(), optimizer.velocity()],
    )
    .expect("Failed to write checkpoint");
}

/// Everything that must match for a checkpoint to be resumed: the network shape,
/// training data and hyperparameters. The data file may move, so only its size is checked.
fn run_identity(config: &TrainingConfig) -> Table {
    let mut identity = Table::new();
    identity.insert("network_info".into(), config.network_info.clone().into());
    identity.insert("data_positions".into(), int(config.data_positions));
    identity.insert("total_super_batches".into(), int(TOTAL_SUPER_BATCHES));
    identity.insert(
        "batches_per_super_batch".into(),
        int(BATCHES_PER_SUPER_BATCH),
    );
    identity.insert("batch_size".into(), int(BATCH_SIZE));
    identity.insert("learning_rate".into(), LEARNING_RATE.into());
    identity.insert("weight_decay".into(), WEIGHT_DECAY.into());
    identity.insert("wdl_weight".into(), WDL_WEIGHT.into());
    identity
}

fn check_run_identity(header: &Table, config: &TrainingConfig) {
    for (key, expected) in run_identity(config) {
        let found = header.get(&key);
        assert!(
            found == Some(&expected),
            "Checkpoint {key} is {found:?} but this run has {expected}"
        );
    }
}

fn int(n: usize) -> Value {
    Value::Integer(i64::try_from(n).unwrap_or(i64::MAX))
}

fn header_int(header: &Table, key: &str) -> i64 {
    header
        .get(key)
        .and_then(Value::as_integer)
        .unwrap_or_else(|| panic!("Checkpoint is missing integer {key}"))
}

fn header_str(header: &Table, key: &str) -> String {
    header
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("Checkpoint is missing string {key}"))
        .to_string()
}

fn header_floats(header: &Table, key: &str) -> Vec<f32> {
    header
        .get(key)
        .and_then(Value::as_array)
        .and_then(|values| {
            values
                .iter()
                .map(|v| v.as_float().map(|f| f as f32))
                .collect()
        })
        .unwrap_or_else(|| panic!("Checkpoint is missing float list {key}"))
}

fn write_training_toml(dir: &Path, sb: usize, stats: &TrainingStats, config: &TrainingConfig) {
    let loss = stats.get_prev_loss();

    let mut doc = Table::new();
    doc.insert(
        "super_batch".into(),
        Value::Integer(i64::try_from(sb).unwrap_or(i64::MAX)),
    );
    doc.insert(
        "super_batches_total".into(),
        Value::Integer(i64::try_from(TOTAL_SUPER_BATCHES).unwrap_or(i64::MAX)),
    );
    doc.insert("network_info".into(), config.network_info.clone().into());
    doc.insert("input_file".into(), config.input_file.clone().into());
    doc.insert("loss".into(), loss.into());

    let guard = Guard::new();
    let loss_history = stats.loss_history.iter(&guard).map(|&v| v.into()).collect();
    doc.insert("loss_history".into(), Value::Array(loss_history));

    let path = dir.join("value.toml");
    let mut file = File::create(path).expect("Failed to create training TOML");
    write!(file, "{doc}").expect("Failed to write training TOML");
}

fn run_tui(
    stats: &TrainingStats,
    stop_signal: Arc<AtomicBool>,
    config: TrainingConfig,
) -> io::Result<()> {
    let stop_clone = Arc::clone(&stop_signal);
    let mut last_sample_time = Instant::now();

    tui::run_inline_tui(
        TUI_TOTAL_HEIGHT,
        || stop_signal.load(Ordering::Relaxed),
        || stop_clone.store(true, Ordering::Relaxed),
        || {
            let now = Instant::now();
            let elapsed = now.duration_since(last_sample_time).as_secs();
            if elapsed >= SAMPLE_INTERVAL_SECS {
                let current_positions = stats.total_positions_processed.load(Ordering::Relaxed);
                let last_positions = stats.last_sample_positions.load(Ordering::Relaxed);
                if last_positions > 0 {
                    let positions_diff = current_positions.saturating_sub(last_positions);
                    let rate_per_hour = (positions_diff * 3600) / elapsed;
                    let _ = stats.recent_rates.push(rate_per_hour);
                    while stats.recent_rates.len() > MAX_RATE_SAMPLES {
                        let _ = stats.recent_rates.pop();
                    }
                }
                stats
                    .last_sample_positions
                    .store(current_positions, Ordering::Relaxed);
                last_sample_time = now;
            }
        },
        |f| render_tui(f, stats, &config),
    )
}

fn render_tui(frame: &mut Frame, stats: &TrainingStats, config: &TrainingConfig) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .margin(1)
        .constraints([
            Constraint::Length(8),  // Progress
            Constraint::Length(4),  // Dataset / Network
            Constraint::Length(4),  // Metrics
            Constraint::Length(10), // Loss chart
        ])
        .split(frame.area());

    let elapsed = stats.start_time.elapsed();
    let super_batch = stats.current_super_batch.load(Ordering::Relaxed);
    let batch_in_super = stats.current_batch_in_super.load(Ordering::Relaxed);
    let total_batches_done = super_batch * BATCHES_PER_SUPER_BATCH + batch_in_super;
    let resumed_from = stats.resumed_from_super_batch.load(Ordering::Relaxed);
    let batches_done_this_run =
        total_batches_done.saturating_sub(resumed_from * BATCHES_PER_SUPER_BATCH);
    let batches_per_sec = if elapsed.as_secs() > 0 {
        batches_done_this_run as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    let batches_remaining = ((TOTAL_SUPER_BATCHES * BATCHES_PER_SUPER_BATCH) as f32
        - total_batches_done as f32)
        .max(0.0);
    let eta_secs = if batches_per_sec > 0.0 {
        (batches_remaining / batches_per_sec as f32) as u64
    } else {
        0
    };

    let guard = Guard::new();
    tui::render_training_progress(
        frame,
        chunks[0],
        &tui::TrainingProgressView {
            elapsed_secs: elapsed.as_secs(),
            samples_per_sec: batches_per_sec * BATCH_SIZE as f64,
            eta_secs,
            super_batch,
            total_super_batches: TOTAL_SUPER_BATCHES,
            batch_in_super,
            batches_per_super_batch: BATCHES_PER_SUPER_BATCH,
            positions_consumed: stats.positions_consumed.load(Ordering::Relaxed),
            data_positions: config.data_positions as u64,
            recent_rates: stats.recent_rates.iter(&guard).copied().collect(),
            lr_history: stats.lr_history.iter(&guard).copied().collect(),
            lr_samples_per_super_batch: LR_SAMPLES_PER_SUPER_BATCH,
        },
    );

    let last_saved = stats.last_saved_net.lock().unwrap().clone();
    tui::render_dataset_boxes(
        frame,
        chunks[1],
        &tui::DatasetBoxesView {
            input_file: &config.input_file,
            data_positions: config.data_positions,
            phase: None,
            network_info: &config.network_info,
            last_saved: last_saved.as_deref(),
        },
    );

    render_info(frame, chunks[2], stats);

    let loss_history: Vec<f32> = stats.loss_history.iter(&guard).copied().collect();
    tui::render_history_chart(
        frame,
        chunks[3],
        &tui::HistoryChartView {
            title: "Loss",
            data: &loss_history,
            x_bound: TOTAL_SUPER_BATCHES as f64,
            y_range_fallback: (0.0, 1.0),
            y_max_clamp: None,
            y_label_precision: 3,
            color: Color::Red,
        },
    );
}

fn render_info(frame: &mut Frame, area: ratatui::layout::Rect, stats: &TrainingStats) {
    let metrics_block = Block::default().borders(Borders::ALL).title("Metrics");
    let metrics_inner = metrics_block.inner(area);
    frame.render_widget(metrics_block, area);

    let metrics_columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
        .split(metrics_inner);

    let current_loss = stats.get_current_avg_loss();
    let lr = f32::from_bits(stats.current_lr.load(Ordering::Relaxed));
    frame.render_widget(
        Paragraph::new(format!("LR:    {:.6}\nLoss:  {:.6}", lr, current_loss)),
        metrics_columns[0],
    );

    let prev_loss = stats.get_prev_loss();
    frame.render_widget(
        Paragraph::new(format!("Prev SB\n{:.6}", prev_loss)),
        metrics_columns[1],
    );
}

fn train_super_batch<S: LRScheduler>(
    network: &mut ValueNetwork,
    optimizer: &mut AdamWOptimizer<ValueNetwork, S>,
    config: &TrainingConfig,
    stats: &TrainingStats,
    data: &mut TrainingData<ValuePosition>,
) {
    let mut batches_processed = 0;
    let mut gradients = ValueNetwork::zeroed();

    while batches_processed < BATCHES_PER_SUPER_BATCH {
        let buffer = data.next_buffer();

        for batch in buffer.chunks(BATCH_SIZE) {
            if batches_processed >= BATCHES_PER_SUPER_BATCH {
                break;
            }

            // SAFETY: ValueNetwork: Zeroable guarantees all-zeros is valid.
            unsafe { ptr::write_bytes((&mut *gradients) as *mut ValueNetwork, 0, 1) };

            let batch_metrics = gradients_batch(network, &mut gradients, batch, config.threads);

            *gradients /= batch.len() as f32;

            optimizer.update(network, &gradients);

            stats.record_batch(batch_metrics);

            // Update current LR
            let lr = optimizer.get_learning_rate();
            stats.current_lr.store(lr.to_bits(), Ordering::Relaxed);

            // Sample LR periodically
            let sample_interval = BATCHES_PER_SUPER_BATCH / LR_SAMPLES_PER_SUPER_BATCH;
            if batches_processed % sample_interval == 0 {
                let _ = stats.lr_history.push(lr);
                while stats.lr_history.len() > MAX_LR_SAMPLES {
                    let _ = stats.lr_history.pop();
                }
            }

            batches_processed += 1;
        }

        stats
            .positions_consumed
            .store(data.positions_consumed(), Ordering::Relaxed);
    }
}

fn gradients_batch(
    network: &ValueNetwork,
    gradients: &mut ValueNetwork,
    batch: &[ValuePosition],
    threads: usize,
) -> BatchMetrics {
    let size = (batch.len() / threads) + 1;

    // SAFETY: Hogwild — this is knowingly unsound (multiple &mut to the same
    // allocation is UB in Rust's memory model regardless of whether races occur).
    // We accept this for performance: alternatives (AtomicF32 CAS loops over 5.9M
    // floats, or per-thread buffers with reduction) are either unavailable on stable
    // or slower than the per-thread approach we replaced. In practice on x86-64,
    // sparse-weight rows (~32/9216 active per position) rarely collide, and gradient
    // noise in the dense output layer is negligible for SGD convergence.
    let gradients_ptr = gradients as *mut ValueNetwork as usize;

    let metrics: Vec<BatchMetrics> = thread::scope(|s| {
        batch
            .chunks(size)
            .map(|chunk| {
                s.spawn(move || {
                    let grads = unsafe { &mut *(gradients_ptr as *mut ValueNetwork) };
                    let mut loss = 0.0;
                    for position in chunk {
                        update_gradient(position, network, grads, &mut loss);
                    }
                    BatchMetrics {
                        loss,
                        processed_count: chunk.len(),
                    }
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });

    metrics
        .into_iter()
        .fold(BatchMetrics::default(), |mut acc, m| {
            acc += m;
            acc
        })
}

fn update_gradient(
    position: &ValuePosition,
    network: &ValueNetwork,
    gradients: &mut ValueNetwork,
    loss: &mut f32,
) {
    let (stm_features, nstm_features) = State::from(position).value_features();
    let features = (stm_features.into(), nstm_features.into());

    let net_out = network.out_with_layers(&features);

    let expected = position.stm_relative_result() as f32 * WDL_WEIGHT
        + position.stm_relative_evaluation() * (1.0 - WDL_WEIGHT);
    let actual = net_out.output_layer()[0];

    let error = actual - expected;
    *loss += error * error;

    network.backprop(
        &features,
        gradients,
        Vector::from_raw([2.0 * error]),
        &net_out,
    );
}
