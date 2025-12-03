use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes256Gcm, Nonce,
};
use clap::Parser;
use crossterm::{
    event::{self, Event, KeyCode},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ml_kem::kem::{Decapsulate, Encapsulate};
use ml_kem::{KemCore, MlKem1024, MlKem512, MlKem768};
use rand::RngCore;
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Cell, Gauge, Paragraph, Row, Table, Tabs},
    Terminal,
};
use serde::{Deserialize, Serialize};
use std::{
    io::{self, stdout, Write as IoWrite},
    time::{Duration, Instant},
};

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Parser, Debug)]
#[command(name = "plainsight-bench")]
#[command(about = "Benchmark suite for ML-KEM steganography system")]
struct Args {
    /// Use CLI output instead of TUI
    #[arg(long)]
    cli: bool,

    /// Number of iterations for benchmarks
    #[arg(short, long, default_value = "25000")]
    iterations: usize,

    /// Export results to JSON file
    #[arg(short, long)]
    output: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct BenchmarkResult {
    name: String,
    mean_ms: f64,
    std_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct MlKemResults {
    variant: String,
    keygen: BenchmarkResult,
    encap: BenchmarkResult,
    decap: BenchmarkResult,
    ciphertext_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct QualityMetrics {
    capacity_percent: u32,
    psnr_db: f64,
    ssim: f64,
    bits_changed_percent: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CapacityEntry {
    message_chars: usize,
    total_payload: usize,
    min_dimension: usize,
}

#[derive(Debug, Serialize, Deserialize, Default)]
struct AllResults {
    mlkem: Vec<MlKemResults>,
    aes: BenchmarkResult,
    lsb_embed: BenchmarkResult,
    lsb_extract: BenchmarkResult,
    quality: Vec<QualityMetrics>,
    capacity: Vec<CapacityEntry>,
}

#[derive(Clone)]
enum BenchmarkState {
    Waiting,
    Running(String),
    Done,
}

struct AppState {
    results: AllResults,
    state: BenchmarkState,
    progress: f64,
    current_task: String,
    selected_tab: usize,
    spinner_frame: usize,
}

impl AppState {
    fn new() -> Self {
        Self {
            results: AllResults::default(),
            state: BenchmarkState::Waiting,
            progress: 0.0,
            current_task: String::new(),
            selected_tab: 0,
            spinner_frame: 0,
        }
    }
}

fn benchmark<F>(name: &str, iterations: usize, mut f: F) -> BenchmarkResult
where
    F: FnMut(),
{
    let mut times = Vec::with_capacity(iterations);

    // Warmup
    for _ in 0..10 {
        f();
    }

    // Actual benchmark
    for _ in 0..iterations {
        let start = Instant::now();
        f();
        let elapsed = start.elapsed();
        times.push(elapsed.as_secs_f64() * 1000.0);
    }

    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let variance = times.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / times.len() as f64;
    let std = variance.sqrt();
    let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = times.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    BenchmarkResult {
        name: name.to_string(),
        mean_ms: mean,
        std_ms: std,
        min_ms: min,
        max_ms: max,
    }
}

fn benchmark_mlkem_512(iterations: usize) -> MlKemResults {
    let mut rng = rand::thread_rng();

    let keygen = benchmark("ML-KEM-512 KeyGen", iterations, || {
        let _ = MlKem512::generate(&mut rng);
    });

    let (dk, ek) = MlKem512::generate(&mut rng);

    let encap = benchmark("ML-KEM-512 Encap", iterations, || {
        let _ = ek.encapsulate(&mut rng);
    });

    let (ct, _ss) = ek.encapsulate(&mut rng).unwrap();

    let decap = benchmark("ML-KEM-512 Decap", iterations, || {
        let _ = dk.decapsulate(&ct);
    });

    MlKemResults {
        variant: "512".to_string(),
        keygen,
        encap,
        decap,
        ciphertext_size: 768,
    }
}

fn benchmark_mlkem_768(iterations: usize) -> MlKemResults {
    let mut rng = rand::thread_rng();

    let keygen = benchmark("ML-KEM-768 KeyGen", iterations, || {
        let _ = MlKem768::generate(&mut rng);
    });

    let (dk, ek) = MlKem768::generate(&mut rng);

    let encap = benchmark("ML-KEM-768 Encap", iterations, || {
        let _ = ek.encapsulate(&mut rng);
    });

    let (ct, _ss) = ek.encapsulate(&mut rng).unwrap();

    let decap = benchmark("ML-KEM-768 Decap", iterations, || {
        let _ = dk.decapsulate(&ct);
    });

    MlKemResults {
        variant: "768".to_string(),
        keygen,
        encap,
        decap,
        ciphertext_size: 1088,
    }
}

fn benchmark_mlkem_1024(iterations: usize) -> MlKemResults {
    let mut rng = rand::thread_rng();

    let keygen = benchmark("ML-KEM-1024 KeyGen", iterations, || {
        let _ = MlKem1024::generate(&mut rng);
    });

    let (dk, ek) = MlKem1024::generate(&mut rng);

    let encap = benchmark("ML-KEM-1024 Encap", iterations, || {
        let _ = ek.encapsulate(&mut rng);
    });

    let (ct, _ss) = ek.encapsulate(&mut rng).unwrap();

    let decap = benchmark("ML-KEM-1024 Decap", iterations, || {
        let _ = dk.decapsulate(&ct);
    });

    MlKemResults {
        variant: "1024".to_string(),
        keygen,
        encap,
        decap,
        ciphertext_size: 1568,
    }
}

fn benchmark_aes(iterations: usize) -> BenchmarkResult {
    let mut rng = rand::thread_rng();
    let mut key = [0u8; 32];
    rng.fill_bytes(&mut key);

    let cipher = Aes256Gcm::new_from_slice(&key).unwrap();
    let nonce = Nonce::from_slice(b"unique nonce");

    let mut plaintext = vec![0u8; 1024];
    rng.fill_bytes(&mut plaintext);

    benchmark("AES-256-GCM Encrypt", iterations, || {
        let _ = cipher.encrypt(nonce, plaintext.as_slice()).unwrap();
    })
}

fn lsb_embed(image_data: &mut [u8], payload: &[u8]) {
    let mut bit_index = 0;
    let total_bits = payload.len() * 8;

    for byte in image_data.iter_mut() {
        if bit_index >= total_bits {
            break;
        }

        let payload_byte = payload[bit_index / 8];
        let bit_pos = 7 - (bit_index % 8);
        let bit = (payload_byte >> bit_pos) & 1;

        *byte = (*byte & 0xFE) | bit;
        bit_index += 1;
    }
}

fn lsb_extract(image_data: &[u8], payload_len: usize) -> Vec<u8> {
    let mut payload = vec![0u8; payload_len];
    let total_bits = payload_len * 8;

    for (bit_index, byte) in image_data.iter().enumerate().take(total_bits) {
        let bit = byte & 1;
        let payload_idx = bit_index / 8;
        let bit_pos = 7 - (bit_index % 8);
        payload[payload_idx] |= bit << bit_pos;
    }

    payload
}

fn benchmark_lsb(iterations: usize) -> (BenchmarkResult, BenchmarkResult) {
    let mut rng = rand::thread_rng();

    let image_size = 512 * 512 * 3;
    let mut image_data = vec![128u8; image_size];

    let mut payload = vec![0u8; 2048];
    rng.fill_bytes(&mut payload);

    let embed = benchmark("LSB Embed", iterations, || {
        let mut img = image_data.clone();
        lsb_embed(&mut img, &payload);
    });

    lsb_embed(&mut image_data, &payload);

    let extract = benchmark("LSB Extract", iterations, || {
        let _ = lsb_extract(&image_data, payload.len());
    });

    (embed, extract)
}

fn calculate_psnr(original: &[u8], modified: &[u8]) -> f64 {
    let mse: f64 = original
        .iter()
        .zip(modified.iter())
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum::<f64>()
        / original.len() as f64;

    if mse == 0.0 {
        return f64::INFINITY;
    }

    10.0 * (255.0_f64.powi(2) / mse).log10()
}

fn calculate_ssim(original: &[u8], modified: &[u8]) -> f64 {
    let n = original.len() as f64;

    let mean_x: f64 = original.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mean_y: f64 = modified.iter().map(|&x| x as f64).sum::<f64>() / n;

    let var_x: f64 = original.iter().map(|&x| (x as f64 - mean_x).powi(2)).sum::<f64>() / n;
    let var_y: f64 = modified.iter().map(|&x| (x as f64 - mean_y).powi(2)).sum::<f64>() / n;

    let covar: f64 = original
        .iter()
        .zip(modified.iter())
        .map(|(&x, &y)| (x as f64 - mean_x) * (y as f64 - mean_y))
        .sum::<f64>()
        / n;

    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);

    ((2.0 * mean_x * mean_y + c1) * (2.0 * covar + c2))
        / ((mean_x.powi(2) + mean_y.powi(2) + c1) * (var_x + var_y + c2))
}

fn calculate_quality_metrics() -> Vec<QualityMetrics> {
    let mut rng = rand::thread_rng();
    let image_size = 512 * 512 * 3;
    let capacity = image_size / 8;

    let capacities = [10, 25, 50, 75, 100];
    let mut results = Vec::new();

    for &percent in &capacities {
        let payload_size = (capacity * percent) / 100;
        let mut payload = vec![0u8; payload_size];
        rng.fill_bytes(&mut payload);

        let original: Vec<u8> = (0..image_size).map(|_| rand::random::<u8>()).collect();
        let mut modified = original.clone();
        lsb_embed(&mut modified, &payload);

        let psnr = calculate_psnr(&original, &modified);
        let ssim = calculate_ssim(&original, &modified);

        let bits_changed: usize = original
            .iter()
            .zip(modified.iter())
            .filter(|(a, b)| a != b)
            .count();
        let bits_changed_percent = (bits_changed as f64 / image_size as f64) * 100.0;

        results.push(QualityMetrics {
            capacity_percent: percent as u32,
            psnr_db: psnr,
            ssim,
            bits_changed_percent,
        });
    }

    results
}

fn calculate_capacity() -> Vec<CapacityEntry> {
    const OVERHEAD: usize = 1104;
    let message_sizes = [100, 500, 1000, 2000, 5000];

    message_sizes
        .iter()
        .map(|&chars| {
            let total = OVERHEAD + chars;
            let bits_needed = total * 8;
            let pixels_needed = (bits_needed + 2) / 3;
            let dimension = (pixels_needed as f64).sqrt().ceil() as usize;

            CapacityEntry {
                message_chars: chars,
                total_payload: total,
                min_dimension: dimension,
            }
        })
        .collect()
}

fn run_all_benchmarks_cli(iterations: usize) -> AllResults {
    let mut spinner_frame = 0;

    let update_spinner = |frame: &mut usize, msg: &str| {
        print!("\r  {} {}...", SPINNER_FRAMES[*frame], msg);
        io::stdout().flush().unwrap();
        *frame = (*frame + 1) % SPINNER_FRAMES.len();
    };

    let finish_spinner = |msg: &str| {
        println!("\r  ✓ {}        ", msg);
    };

    println!("Running benchmarks ({} iterations)...\n", iterations);

    update_spinner(&mut spinner_frame, "ML-KEM-512");
    let mlkem_512 = benchmark_mlkem_512(iterations);
    finish_spinner("ML-KEM-512");

    update_spinner(&mut spinner_frame, "ML-KEM-768");
    let mlkem_768 = benchmark_mlkem_768(iterations);
    finish_spinner("ML-KEM-768");

    update_spinner(&mut spinner_frame, "ML-KEM-1024");
    let mlkem_1024 = benchmark_mlkem_1024(iterations);
    finish_spinner("ML-KEM-1024");

    update_spinner(&mut spinner_frame, "AES-256-GCM");
    let aes = benchmark_aes(iterations);
    finish_spinner("AES-256-GCM");

    update_spinner(&mut spinner_frame, "LSB Steganography");
    let (lsb_embed, lsb_extract) = benchmark_lsb(iterations);
    finish_spinner("LSB Steganography");

    update_spinner(&mut spinner_frame, "Quality Metrics");
    let quality = calculate_quality_metrics();
    finish_spinner("Quality Metrics");

    let capacity = calculate_capacity();

    AllResults {
        mlkem: vec![mlkem_512, mlkem_768, mlkem_1024],
        aes,
        lsb_embed,
        lsb_extract,
        quality,
        capacity,
    }
}

fn print_cli_results(results: &AllResults) {
    println!("\n{}", "=".repeat(70));
    println!("  PLAINSIGHT BENCHMARK RESULTS");
    println!("{}\n", "=".repeat(70));

    println!("ML-KEM Performance (Post-quantum key encapsulation):");
    println!("{:-<70}", "");
    println!(
        "{:<12} {:>10} {:>10} {:>10} {:>10}",
        "Variant", "KeyGen", "Encap", "Decap", "CT Size"
    );
    println!("{:-<70}", "");

    for m in &results.mlkem {
        println!(
            "{:<12} {:>9.3}ms {:>9.3}ms {:>9.3}ms {:>9}B",
            format!("ML-KEM-{}", m.variant),
            m.keygen.mean_ms,
            m.encap.mean_ms,
            m.decap.mean_ms,
            m.ciphertext_size
        );
    }

    println!("\nAES-256-GCM (Authenticated symmetric encryption):");
    println!("{:-<70}", "");
    println!("Encryption (1KB): {:.4}ms", results.aes.mean_ms);

    println!("\nLSB Steganography (512x512 image, hiding data in pixel bits):");
    println!("{:-<70}", "");
    println!("Embedding:  {:.3}ms", results.lsb_embed.mean_ms);
    println!("Extraction: {:.4}ms", results.lsb_extract.mean_ms);

    println!("\nImage Quality (Higher PSNR = less visible changes, >40dB invisible):");
    println!("{:-<70}", "");
    println!(
        "{:<12} {:>12} {:>12} {:>15}",
        "Capacity", "PSNR (dB)", "SSIM", "Bits Changed"
    );
    println!("{:-<70}", "");
    for q in &results.quality {
        println!(
            "{:<12} {:>11.2} {:>12.6} {:>14.2}%",
            format!("{}%", q.capacity_percent),
            q.psnr_db,
            q.ssim,
            q.bits_changed_percent
        );
    }

    println!("\nCapacity Analysis (1104 byte overhead per message):");
    println!("{:-<70}", "");
    println!(
        "{:<15} {:>15} {:>15}",
        "Message", "Total Payload", "Min Image"
    );
    println!("{:-<70}", "");
    for c in &results.capacity {
        println!(
            "{:<15} {:>14}B {:>12}x{}",
            format!("{} chars", c.message_chars),
            c.total_payload,
            c.min_dimension,
            c.min_dimension
        );
    }

    println!("\n{}", "=".repeat(70));
}

fn run_tui(iterations: usize) -> io::Result<AllResults> {
    enable_raw_mode()?;
    let mut stdout = stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = AppState::new();
    let tab_titles = vec!["Performance", "Quality", "Capacity"];

    let tasks = vec![
        "ML-KEM-512",
        "ML-KEM-768",
        "ML-KEM-1024",
        "AES-256-GCM",
        "LSB Steganography",
        "Quality Metrics",
        "Capacity Analysis",
    ];
    let total_tasks = tasks.len();
    let mut current_task_idx = 0;

    // Initialize with placeholder data
    app.results.capacity = calculate_capacity();
    app.state = BenchmarkState::Running(tasks[0].to_string());
    app.current_task = tasks[0].to_string();

    loop {
        // Update spinner
        app.spinner_frame = (app.spinner_frame + 1) % SPINNER_FRAMES.len();

        terminal.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .margin(1)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Length(3),
                    Constraint::Length(3),
                    Constraint::Min(10),
                    Constraint::Length(2),
                ])
                .split(f.area());

            // Title
            let title = Paragraph::new(Line::from(vec![Span::styled(
                " PLAINSIGHT BENCHMARK RESULTS ",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )]))
            .block(Block::default().borders(Borders::ALL));
            f.render_widget(title, chunks[0]);

            // Progress bar or tabs
            match &app.state {
                BenchmarkState::Running(task) => {
                    let progress_text = format!(
                        " {} Running: {} ({}/{}) ",
                        SPINNER_FRAMES[app.spinner_frame],
                        task,
                        current_task_idx + 1,
                        total_tasks
                    );
                    let gauge = Gauge::default()
                        .block(Block::default().borders(Borders::ALL).title(" Progress "))
                        .gauge_style(Style::default().fg(Color::Cyan))
                        .ratio(app.progress)
                        .label(progress_text);
                    f.render_widget(gauge, chunks[1]);

                    // Show tabs but grayed out during loading
                    let tabs = Tabs::new(tab_titles.clone())
                        .block(Block::default().borders(Borders::ALL))
                        .select(app.selected_tab)
                        .style(Style::default().fg(Color::DarkGray));
                    f.render_widget(tabs, chunks[2]);
                }
                BenchmarkState::Done => {
                    let done_text = Paragraph::new(Line::from(vec![
                        Span::styled(" ✓ ", Style::default().fg(Color::Green)),
                        Span::raw("All benchmarks complete! Use ←/→ to browse results."),
                    ]))
                    .block(Block::default().borders(Borders::ALL));
                    f.render_widget(done_text, chunks[1]);

                    let tabs = Tabs::new(tab_titles.clone())
                        .block(Block::default().borders(Borders::ALL))
                        .select(app.selected_tab)
                        .style(Style::default().fg(Color::White))
                        .highlight_style(
                            Style::default()
                                .fg(Color::Yellow)
                                .add_modifier(Modifier::BOLD),
                        );
                    f.render_widget(tabs, chunks[2]);
                }
                _ => {}
            }

            // Content
            match app.selected_tab {
                0 => render_performance_tab(f, chunks[3], &app.results, matches!(app.state, BenchmarkState::Running(_))),
                1 => render_quality_tab(f, chunks[3], &app.results, matches!(app.state, BenchmarkState::Running(_))),
                2 => render_capacity_tab(f, chunks[3], &app.results),
                _ => {}
            }

            // Footer
            let footer_text = match &app.state {
                BenchmarkState::Running(_) => " Running benchmarks... Press 'q' to quit ",
                BenchmarkState::Done => " ←/→ switch tabs | q quit ",
                _ => "",
            };
            let footer = Paragraph::new(Line::from(vec![
                Span::styled(footer_text, Style::default().fg(Color::DarkGray)),
            ]));
            f.render_widget(footer, chunks[4]);
        })?;

        // Run benchmarks incrementally
        if let BenchmarkState::Running(_) = app.state {
            match current_task_idx {
                0 => {
                    app.results.mlkem.push(benchmark_mlkem_512(iterations));
                }
                1 => {
                    app.results.mlkem.push(benchmark_mlkem_768(iterations));
                }
                2 => {
                    app.results.mlkem.push(benchmark_mlkem_1024(iterations));
                }
                3 => {
                    app.results.aes = benchmark_aes(iterations);
                }
                4 => {
                    let (embed, extract) = benchmark_lsb(iterations);
                    app.results.lsb_embed = embed;
                    app.results.lsb_extract = extract;
                }
                5 => {
                    app.results.quality = calculate_quality_metrics();
                }
                6 => {
                    app.state = BenchmarkState::Done;
                }
                _ => {}
            }

            current_task_idx += 1;
            app.progress = current_task_idx as f64 / total_tasks as f64;

            if current_task_idx < tasks.len() {
                app.current_task = tasks[current_task_idx].to_string();
                app.state = BenchmarkState::Running(tasks[current_task_idx].to_string());
            }
        }

        // Handle input (non-blocking during benchmarks)
        if event::poll(Duration::from_millis(10))? {
            if let Event::Key(key) = event::read()? {
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => break,
                    KeyCode::Left | KeyCode::Char('h') if matches!(app.state, BenchmarkState::Done) => {
                        app.selected_tab = if app.selected_tab == 0 {
                            tab_titles.len() - 1
                        } else {
                            app.selected_tab - 1
                        };
                    }
                    KeyCode::Right | KeyCode::Char('l') if matches!(app.state, BenchmarkState::Done) => {
                        app.selected_tab = (app.selected_tab + 1) % tab_titles.len();
                    }
                    _ => {}
                }
            }
        }
    }

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    Ok(app.results)
}

fn render_performance_tab(f: &mut ratatui::Frame, area: ratatui::layout::Rect, results: &AllResults, loading: bool) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8),
            Constraint::Length(5),
            Constraint::Min(5),
        ])
        .split(area);

    // ML-KEM Table
    let mlkem_rows: Vec<Row> = if results.mlkem.is_empty() && loading {
        vec![Row::new(vec![Cell::from("Running...").style(Style::default().fg(Color::DarkGray))])]
    } else {
        results
            .mlkem
            .iter()
            .map(|m| {
                Row::new(vec![
                    Cell::from(format!("ML-KEM-{}", m.variant)),
                    Cell::from(format!("{:.3} ms", m.keygen.mean_ms)),
                    Cell::from(format!("{:.3} ms", m.encap.mean_ms)),
                    Cell::from(format!("{:.3} ms", m.decap.mean_ms)),
                    Cell::from(format!("{} B", m.ciphertext_size)),
                ])
            })
            .collect()
    };

    let mlkem_table = Table::new(
        mlkem_rows,
        [
            Constraint::Length(14),
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(10),
        ],
    )
    .header(
        Row::new(vec!["Variant", "KeyGen", "Encap", "Decap", "CT Size"])
            .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .title(" ML-KEM ─ Post-quantum key exchange ")
            .borders(Borders::ALL),
    );
    f.render_widget(mlkem_table, chunks[0]);

    // AES
    let aes_content = if results.aes.mean_ms == 0.0 && loading {
        vec![Line::from(Span::styled("  Running...", Style::default().fg(Color::DarkGray)))]
    } else {
        vec![
            Line::from(format!("  Encryption (1KB): {:.4} ms", results.aes.mean_ms)),
            Line::from(""),
            Line::from(Span::styled(
                "  Encrypts message after key exchange",
                Style::default().fg(Color::DarkGray),
            )),
        ]
    };
    let aes_text = Paragraph::new(aes_content)
        .block(
            Block::default()
                .title(" AES-256-GCM ─ Authenticated encryption ")
                .borders(Borders::ALL),
        );
    f.render_widget(aes_text, chunks[1]);

    // LSB
    let lsb_content = if results.lsb_embed.mean_ms == 0.0 && loading {
        vec![Line::from(Span::styled("  Running...", Style::default().fg(Color::DarkGray)))]
    } else {
        vec![
            Line::from(format!(
                "  Embedding:  {:.3} ms    Extraction: {:.4} ms",
                results.lsb_embed.mean_ms, results.lsb_extract.mean_ms
            )),
            Line::from(""),
            Line::from(Span::styled(
                "  Hides data in least significant bits of pixel values",
                Style::default().fg(Color::DarkGray),
            )),
        ]
    };
    let lsb_text = Paragraph::new(lsb_content)
        .block(
            Block::default()
                .title(" LSB Steganography ─ 512x512 image ")
                .borders(Borders::ALL),
        );
    f.render_widget(lsb_text, chunks[2]);
}

fn render_quality_tab(f: &mut ratatui::Frame, area: ratatui::layout::Rect, results: &AllResults, loading: bool) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(10), Constraint::Length(4)])
        .split(area);

    let quality_rows: Vec<Row> = if results.quality.is_empty() && loading {
        vec![Row::new(vec![Cell::from("Running...").style(Style::default().fg(Color::DarkGray))])]
    } else {
        results
            .quality
            .iter()
            .map(|q| {
                let psnr_color = if q.psnr_db > 50.0 {
                    Color::Green
                } else if q.psnr_db > 40.0 {
                    Color::Yellow
                } else {
                    Color::Red
                };

                Row::new(vec![
                    Cell::from(format!("{}%", q.capacity_percent)),
                    Cell::from(format!("{:.2}", q.psnr_db)).style(Style::default().fg(psnr_color)),
                    Cell::from(format!("{:.6}", q.ssim)),
                    Cell::from(format!("{:.2}%", q.bits_changed_percent)),
                ])
            })
            .collect()
    };

    let quality_table = Table::new(
        quality_rows,
        [
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(14),
        ],
    )
    .header(
        Row::new(vec!["Capacity", "PSNR (dB)", "SSIM", "Bits Changed"])
            .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .title(" Image Quality Metrics ")
            .borders(Borders::ALL),
    );
    f.render_widget(quality_table, chunks[0]);

    let legend = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("PSNR", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(": Peak Signal-to-Noise Ratio (>40dB = invisible to humans)"),
        ]),
        Line::from(vec![
            Span::styled("SSIM", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(": Structural Similarity (1.0 = identical)"),
        ]),
    ])
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(legend, chunks[1]);
}

fn render_capacity_tab(f: &mut ratatui::Frame, area: ratatui::layout::Rect, results: &AllResults) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(10), Constraint::Length(5)])
        .split(area);

    let capacity_rows: Vec<Row> = results
        .capacity
        .iter()
        .map(|c| {
            Row::new(vec![
                Cell::from(format!("{} chars", c.message_chars)),
                Cell::from(format!("{} B", c.total_payload)),
                Cell::from(format!("{}x{}", c.min_dimension, c.min_dimension)),
            ])
        })
        .collect();

    let capacity_table = Table::new(
        capacity_rows,
        [
            Constraint::Length(15),
            Constraint::Length(15),
            Constraint::Length(15),
        ],
    )
    .header(
        Row::new(vec!["Message Size", "Total Payload", "Min Image"])
            .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .title(" Capacity Analysis ")
            .borders(Borders::ALL),
    );
    f.render_widget(capacity_table, chunks[0]);

    let info = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("Overhead: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw("1104 bytes (1088B ML-KEM ciphertext + 12B IV + 4B length)"),
        ]),
        Line::from(vec![
            Span::styled("Capacity: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw("3 bits per pixel (1 bit per RGB channel)"),
        ]),
        Line::from(vec![
            Span::styled("1080p image: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw("can hide ~750KB of data"),
        ]),
    ])
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(info, chunks[1]);
}

fn main() -> io::Result<()> {
    let args = Args::parse();

    let results = if args.cli {
        let results = run_all_benchmarks_cli(args.iterations);
        print_cli_results(&results);
        results
    } else {
        run_tui(args.iterations)?
    };

    if let Some(output_path) = &args.output {
        let json = serde_json::to_string_pretty(&results).unwrap();
        std::fs::write(output_path, json)?;
        if args.cli {
            println!("\nResults saved to: {}", output_path);
        }
    }

    Ok(())
}
