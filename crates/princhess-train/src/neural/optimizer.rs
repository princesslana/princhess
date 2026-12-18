use std::marker::PhantomData;
use std::mem;

use crate::neural::lr_scheduler::LRScheduler;
use crate::neural::optimizable::Optimizable;
use crate::neural::parallel;

pub struct AdamWOptimizer<N: Optimizable, S: LRScheduler> {
    momentum: Vec<f32>,
    velocity: Vec<f32>,
    scheduler: S,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    step: u32,
    threads: usize,
    _phantom: PhantomData<N>,
}

impl<N: Optimizable, S: LRScheduler> AdamWOptimizer<N, S> {
    pub fn new(network: &N, scheduler: S) -> Self {
        let count = network.params().len();
        Self {
            momentum: vec![0.0; count],
            velocity: vec![0.0; count],
            scheduler,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
            step: 0,
            threads: 1,
            _phantom: PhantomData,
        }
    }

    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Applies `grad / grad_divisor` and leaves `grad` zeroed for the next batch: averaging and
    /// zeroing are fused into the update instead of being separate passes over the gradients.
    pub fn update(&mut self, network: &mut N, grad: &mut N, grad_divisor: f32) {
        self.step += 1;
        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        let lr = self.scheduler.get_lr(self.step);
        let (beta1, beta2, eps, wd) = (self.beta1, self.beta2, self.epsilon, self.weight_decay);

        let params = network.params_mut();
        let chunk = parallel::chunk_len(params.len(), self.threads);
        let chunks = params
            .chunks_mut(chunk)
            .zip(grad.params_mut().chunks_mut(chunk))
            .zip(self.momentum.chunks_mut(chunk))
            .zip(self.velocity.chunks_mut(chunk));

        parallel::for_each(chunks, |(((params, grad), momentum), velocity)| {
            for (((p, g), m), v) in params.iter_mut().zip(grad).zip(momentum).zip(velocity) {
                let g = mem::take(g) / grad_divisor;
                *m = beta1 * *m + (1.0 - beta1) * g;
                *v = beta2 * *v + (1.0 - beta2) * g * g;
                let m_hat = *m / bc1;
                let v_hat = *v / bc2;
                *p -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * *p);
            }
        });
    }

    pub fn get_step(&self) -> u32 {
        self.step
    }

    pub fn momentum(&self) -> &[f32] {
        &self.momentum
    }

    pub fn velocity(&self) -> &[f32] {
        &self.velocity
    }

    /// # Panics
    ///
    /// Panics if the moment vectors don't match the network's parameter count.
    pub fn restore(&mut self, momentum: &[f32], velocity: &[f32], step: u32) {
        self.momentum.copy_from_slice(momentum);
        self.velocity.copy_from_slice(velocity);
        self.step = step;
    }

    pub fn get_learning_rate(&self) -> f32 {
        self.scheduler.get_lr(self.step)
    }
}
