# When More Neuronal Complexity Becomes Pathological: Dendritic Spine Tortuosity and Maladaptive Neuroplasticity

[Original Notion notebook](https://app.notion.com/p/42863368162581f18fabc2f382f1cd68)

Section 5 is the scientific starting point for the passive cable and diffusion experiment.

# 5. Spine geometry and neuronal computation

## 5.1 Electrical resistance

For an ideal cylindrical neck:

$$
R_{\mathrm{neck}}=\frac{\rho L}{\pi r^2}
$$

For varying cross section:

$$
R_{\mathrm{neck}}=\int_0^L\frac{\rho(s)}{A(s)}\,ds
$$

Constrictions can disproportionately influence resistance. Doubling length doubles resistance; halving diameter quadruples it under this idealization.

## 5.2 Worked example replacing the interactive model

Assume cytoplasmic resistivity 1.5 Ω·m, endpoint separation 0.8 µm, tortuosity 1.5, diameter 100 nm. Path length is 1.2 µm and idealized resistance is approximately 229 MΩ. These are illustrative assumptions, not measured biological values. Increasing tortuosity at fixed endpoint separation increases path length; changing curvature while keeping path length and cross section fixed is a different experiment.

| Geometry change | Ideal resistance change |
| --- | --- |
| Double length | 2× |
| Halve diameter | 4× |
| Both | 8× |

[Araya et al., 2006](https://pmc.ncbi.nlm.nih.gov/articles/PMC1693855/) · [Tønnesen et al., 2014](https://www.nature.com/articles/nn.3682)

## 5.3 Electrical compartmentalization

A high-resistance neck may amplify local head depolarization and facilitate NMDA activation or calcium-dependent plasticity. This supports input-specific computation. Excessive isolation could alter transmission of current to the dendrite or participation in coordinated plasticity. Effects depend on synaptic conductance, receptors, dendritic impedance, and active channels; a long neck is not universally a weak synapse.

## 5.4 Biochemical diffusion

$$
\tau_{\mathrm{exchange}}\approx\frac{VL}{DA}
$$

V is head volume, D diffusion coefficient, L neck length, A cross-sectional area. Longer or narrower necks tend to prolong equilibration. Calcium, proteins, second messengers, small GTPases and receptor trafficking may be affected. Geometry-dependent compartmentalization is well supported; independent pathological effects of curvature remain much less established.
