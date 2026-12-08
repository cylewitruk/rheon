//! Trainable parameters, as plans name them.

/// Trainable parameters a stage reads and adds gradients to. A plan names sets, as an expert's are known only once its route has landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ParamUse {
    /// Those of part `0`: its products' terms, and its base tensors that train.
    Part(u16),
    /// Those of layer `0`'s routed experts: their terms, and their base matrices that train.
    Experts(u16),
    /// Rows of table `0` that the step's tokens name.
    Rows(u16),
}
