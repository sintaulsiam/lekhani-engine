use lekhani_neural::{Seq2SeqModel, TransformerTransliterator};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

fn pct(n: usize, d: usize) -> f64 {
    if d == 0 {
        0.0
    } else {
        (n as f64) * 100.0 / (d as f64)
    }
}

fn main() {
    let eval_path = Path::new("data/corpus/master/eval_5k.tsv");
    let reader = BufReader::new(File::open(eval_path).expect("eval_5k.tsv missing"));
    let pairs: Vec<(String, String)> = reader
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| {
            let mut it = line.split('\t');
            let bn = it.next()?.trim().to_string();
            let lat = it.next()?.trim().to_string();
            if bn.is_empty() || lat.is_empty() {
                None
            } else {
                Some((bn, lat))
            }
        })
        .take(1000)
        .collect();

    println!(
        "=== Head-to-Head Neural Transliteration Benchmark ({} leak-free Dakshina test pairs) ===\n",
        pairs.len()
    );

    // 1. Bundled 302 KB BiGRU (unconstrained greedy beam=1)
    let gru_path = Path::new(
        "/mnt/data/lekhani-android/android/app/src/main/assets/dictionaries/seq2seq_transliterator_int8.bin",
    );
    if gru_path.is_file() {
        let t_load = Instant::now();
        let gru = Seq2SeqModel::load(gru_path).expect("load BiGRU");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let mut scratch = gru.create_scratch();
        let mut top1 = 0usize;
        let mut times = Vec::with_capacity(pairs.len());
        for (bn, lat) in &pairs {
            let t = Instant::now();
            let cands = gru.transliterate(lat, 1, &mut scratch);
            times.push(t.elapsed().as_secs_f64() * 1000.0);
            if cands.first().map(String::as_str) == Some(bn.as_str()) {
                top1 += 1;
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = times.iter().sum::<f64>() / times.len() as f64;
        let p50 = times[times.len() / 2];
        let p95 = times[(times.len() * 95) / 100];
        println!(
            "BiGRU INT8 (302 KB)        | load={load_ms:>5.2} ms | Top-1={top1:>4}/{} ({:>5.2}%) | avg={avg:.2} ms | p50={p50:.2} ms | p95={p95:.2} ms",
            pairs.len(),
            pct(top1, pairs.len()),
        );
    }

    // 2. New 847 KB Transformer (LKTR v1, greedy)
    let tr_path = Path::new(
        "/mnt/data/lekhani-android/android/app/src/main/assets/dictionaries/transformer_pro_int8.bin",
    );
    if tr_path.is_file() {
        let t_load = Instant::now();
        let tr = TransformerTransliterator::from_file(tr_path).expect("load Transformer");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let mut scratch = tr.create_scratch();
        let mut top1 = 0usize;
        let mut times = Vec::with_capacity(pairs.len());
        for (bn, lat) in &pairs {
            let t = Instant::now();
            let out = tr
                .transliterate_greedy(lat, &mut scratch)
                .unwrap_or_default();
            times.push(t.elapsed().as_secs_f64() * 1000.0);
            if out == *bn {
                top1 += 1;
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = times.iter().sum::<f64>() / times.len() as f64;
        let p50 = times[times.len() / 2];
        let p95 = times[(times.len() * 95) / 100];
        println!(
            "Transformer INT8 (847 KB)  | load={load_ms:>5.2} ms | Top-1={top1:>4}/{} ({:>5.2}%) | avg={avg:.2} ms | p50={p50:.2} ms | p95={p95:.2} ms",
            pairs.len(),
            pct(top1, pairs.len()),
        );

        // 3. Transformer beam=4 (Top-1 and Top-4 recall)
        let mut b_top1 = 0usize;
        let mut b_top4 = 0usize;
        let mut b_times = Vec::with_capacity(pairs.len());
        for (bn, lat) in &pairs {
            let t = Instant::now();
            let cands = tr.transliterate_beam(lat, 4, &mut scratch);
            b_times.push(t.elapsed().as_secs_f64() * 1000.0);
            if cands.first().map(|(s, _)| s.as_str()) == Some(bn.as_str()) {
                b_top1 += 1;
            }
            if cands.iter().take(4).any(|(s, _)| s == bn) {
                b_top4 += 1;
            }
        }
        b_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let b_avg = b_times.iter().sum::<f64>() / b_times.len() as f64;
        let b_p50 = b_times[b_times.len() / 2];
        let b_p95 = b_times[(b_times.len() * 95) / 100];
        println!(
            "Transformer beam=4 (raw)   | Top-1={b_top1:>4}/{} ({:>5.2}%) | Top-4={b_top4:>4}/{} ({:>5.2}%) | avg={b_avg:.2} ms | p50={b_p50:.2} ms | p95={b_p95:.2} ms",
            pairs.len(),
            pct(b_top1, pairs.len()),
            pairs.len(),
            pct(b_top4, pairs.len()),
        );
    }
}
