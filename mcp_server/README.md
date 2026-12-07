# Glyph Vector V13 MCP Server

Stdio Model Context Protocol (MCP) server exposing the V13 vectorization pipeline (default checkpoint `v14_multi/run_v14_tron/moc_v14b8_a50.pt` since the evening of 2026-12-07, a 50/50 weight average of the v12 baseline and the V14 retrain; previously GeoPrim `v13_multi/run_v13_geoprim/best.pt`, still selectable with `checkpoint=...`; `GlyphBoundaryNetV10` architecture, V13 post-processing, and join smoothing; the same pipeline as `v13_multi/infer_v13.py`; switched from V10 on 2026-12-07) so AI assistants (**Antigravity**, **Claude Desktop**, **Claude Code**, **Cursor**) can inspect raster glyph images and generate Adobe Illustrator-ready SVG/PDF curves directly.

## Exposed Tools

- **`get_model_info(checkpoint="", config="")`**
  Returns the pipeline (`v13`), the loaded checkpoint path, SHA-256 hash, parameter count (`432,058`), active device (`cuda`/`cpu`), and export config (default `v13_multi/export_config_noi_tron.json`).
- **`inspect_glyph_image(image_path)`**
  Reads image resolution, DPI metadata, input profile, ink pixel count, estimated stroke width, and the line regions the V13 pipeline will vectorize, without generating files.
- **`vectorize_image(image_path, output_svg="", checkpoint="", config="", already_framed=False)`**
  Runs the V13 pipeline (model cached in memory), exports `_v13.svg`, `_page.svg`, `_page.pdf`, `.png`, and `.json`, and reports `anchor_points`, `legacy_fallback_regions`, `iou`, `mean_boundary_distance_px`, and `topology`.

## Client Configuration

Install dependencies from the repo root:
```bash
pip install -r requirements.txt
```

### Antigravity / Claude Desktop / Cursor (`mcp_config.json`)
Replace the Python path and repository path for your machine:

```json
{
  "mcpServers": {
    "glyph-vector": {
      "command": "C:/Users/Admin/Anaconda3/python.exe",
      "args": [
        "D:/glyph_vector/mcp_server/glyph_vector_mcp.py"
      ]
    }
  }
}
```

### Claude Code CLI
```bash
claude mcp add glyph-vector -- python /absolute/path/to/glyph-vector/mcp_server/glyph_vector_mcp.py
```

### Self-Test
Verify locally before connecting an AI client:
```bash
python mcp_server/glyph_vector_mcp.py --self-test
```
