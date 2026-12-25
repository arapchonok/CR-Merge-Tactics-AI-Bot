use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;

// Simulate the remaining lobby after a detailed combat forecast.
// Integer PRNG and thresholds match the portable evaluator bit for bit.
fn rollout(mut hp: Vec<i32>, edge: i32, mut seed: u32) -> usize {
    let mut draw = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 8
    };
    let mut alive = Vec::with_capacity(4);
    for turn in 0..30 {
        alive.clear();
        alive.extend((0..hp.len()).filter(|&j| hp[j] > 0));
        if hp[0] <= 0 {return (1 + alive.len()).min(hp.len())}
        if alive.len() < 2 {return 1}
        for j in (1..alive.len()).rev() {
            alive.swap(j, draw() as usize % (j+1));
        }
        let advantage = edge*5/(5+turn);
        for pair in alive.chunks_exact(2) {
            let (a,b) = (pair[0],pair[1]);
            let cut = 5000 + advantage*((a==0) as i32 - (b==0) as i32);
            let loser = if (draw()%10000) < cut as u32 {b} else {a};
            hp[loser] -= 2+(draw()%4) as i32;
        }
    }
    1+hp[1..].iter().filter(|&&v| v>hp[0]).count()
}

#[pyfunction]
fn ranks(batch: Vec<(Vec<i32>, i32, u32)>, samples: u32) -> PyResult<Vec<[u32;4]>> {
    if samples == 0 || samples > 4096 {return Err(PyValueError::new_err("samples"))}
    batch.into_iter().map(|(hp,edge,seed)| {
        if !(2..=4).contains(&hp.len()) || !(-3500..=3500).contains(&edge) {
            return Err(PyValueError::new_err("invalid lobby"));
        }
        let mut counts = [0;4];
        for i in 0..samples {
            counts[rollout(hp.clone(),edge,seed.wrapping_add(i.wrapping_mul(2654435761)))-1]+=1;
        }
        Ok(counts)
    }).collect()
}

#[pymodule]
fn dd2_native(m: &Bound<'_,PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ranks,m)?)?;
    Ok(())
}
