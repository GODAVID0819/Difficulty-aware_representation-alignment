# Latent perturbation figures

Compile `preview.tex` with pdfLaTeX to see the main result and optional controls. It uses the ICLR style if installed. Run twice to resolve references.

For the current class report, copy the two PDFs in `figures/` and the three files `latent_response.tex`, `latent_controls.tex` and `perturbation_rows.tex` to the corresponding Overleaf directories. The existing preamble includes the required packages.

- To reproduce the suggested main section, keep the subsection heading and label `sec:latent-perturbations` and replace the outline under it with `\input{latent_response}`.
- The optional controls can follow `\input{agent_log}` in the appendix with `\clearpage` and `\input{latent_controls}`.
- To use just the main figure and caption, copy the figure environment in `latent_response.tex`. Use the PDF to keep vector text and markers.

The main examples use image 2 (golden retriever), seed 0 and unedited SNR 0.669. The gray mask excludes the union of both disk positions. The heatmaps display per-pixel RGB RMSE calculated from saved 8-bit outputs and saturate at 0.15. The paired plots and table use the original unquantized measurements.

Each row in `points.csv` represents one image and model under one condition, averaged over two seeds. The per-image ratio is random RMSE divided by shift RMSE. The table uses the ratio of the two means across images. The reference and perturbed outputs share random draws within each model. The table includes the higher-noise reversal in average outside RMSE.

The relative edit lengths are approximately 1.00 for the VAE and 0.73 for the RAE. These probes compare two complete systems. They do not measure the effect of turning REPA on or off.
