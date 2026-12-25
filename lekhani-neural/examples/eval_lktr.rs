use lekhani_neural::TransformerTransliterator;
use std::path::Path;
use std::time::Instant;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/home/smsiam/Downloads/transformer_pro_int8.bin".to_string());
    let t0 = Instant::now();
    let model = match TransformerTransliterator::from_file(Path::new(&path)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("LOAD FAILED: {e}");
            std::process::exit(1);
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Loaded OK in {load_ms:.2} ms | src_vocab={} tgt_vocab={} d_model={} n_heads={} d_ff={} enc={} dec={} max_seq={} act={:?}",
        model.config.src_vocab_size,
        model.config.tgt_vocab_size,
        model.config.d_model,
        model.config.n_heads,
        model.config.d_ff,
        model.config.n_enc_layers,
        model.config.n_dec_layers,
        model.config.max_seq_len,
        model.config.activation,
    );

    let mut scratch = model.create_scratch();
    let words = [
        "bangladesh",
        "dhaka",
        "ami",
        "tumi",
        "bhalobasha",
        "dicchi",
        "jacchi",
        "khacchi",
        "korchi",
        "sotto",
        "kosto",
        "bondhu",
        "bisshobiddaloy",
        "studio",
        "national",
        "computer",
        "mobile",
        "facebook",
        "abdullah",
        "kemon",
        "achen",
        "thikache",
        "shobdo",
        "proshno",
    ];

    let mut times_ms = Vec::with_capacity(words.len());
    println!("\n{:<18} {:<20} {:>8}", "INPUT", "OUTPUT", "LAT(ms)");
    println!("{}", "-".repeat(50));
    for w in words {
        let s = Instant::now();
        let out = model
            .transliterate_greedy(w, &mut scratch)
            .unwrap_or_default();
        let ms = s.elapsed().as_secs_f64() * 1000.0;
        times_ms.push(ms);
        println!("{w:<18} {out:<20} {ms:>8.2}");
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg: f64 = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
    let p50 = times_ms[times_ms.len() / 2];
    let p95 = times_ms[(times_ms.len() * 95) / 100];
    println!("\nLatency: avg={avg:.2} ms | p50={p50:.2} ms | p95={p95:.2} ms");
}
