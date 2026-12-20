# Pixel RAW Enhancer – UML diagrams

## Class diagram

```mermaid
classDiagram
    direction LR

    class MainWindow {
        QThreadPool pool
        str path
        ndarray lin
        ndarray small
        float small_scale
        Background bg
        Params base
        float base_ev
        open_file(path)
        apply_auto()
        apply_astro()
        params() Params
        set_params(p)
        schedule_render()
        export_dialog()
    }
    class Job {
        tag
        fn
        args
        run()
    }
    class _Signals {
        done(tag, result)
        failed(tag, msg)
    }
    class ImageView {
        set_image(rgb8)
        clicked(rx, ry)
    }
    class ParamSlider {
        value() float
        set_value(v)
    }
    class Params {
        exposure, temperature, tint
        highlights, shadows, contrast
        vibrance, saturation
        denoise_luma, denoise_chroma, smooth
        clarity, sharpen_*
        bg_removal, black_point
        structure, stars
    }
    class Background {
        ndarray coeffs
        float aspect
        float ref
        ndarray floor
        ndarray env
    }
    class GainMap {
        top, left, bottom, right
        plane, planes
        row_pitch, col_pitch
        spacing_v, spacing_h
        origin_v, origin_h
        ndarray data
    }
    class pipeline {
        <<module>>
        load_raw(path, lens_correction)
        fit_background(img) Background
        process(lin, p, scale, bg, region)
        auto_exposure(lin)
        auto_params(lin) Params
        auto_astro_params(lin, small, bg) Params
        save_image(path, rgb16)
    }
    class gainmap {
        <<module>>
        read_gain_maps(path) list~GainMap~
        apply_gain_maps(raw, maps)
    }

    MainWindow *-- ImageView
    MainWindow *-- "many" ParamSlider
    MainWindow ..> Job : creates
    Job *-- _Signals
    MainWindow ..> pipeline : calls (via Job)
    MainWindow o-- Params
    MainWindow o-- Background
    pipeline ..> gainmap : lens correction
    pipeline ..> Params
    pipeline ..> Background
    gainmap ..> GainMap
```

All heavy work runs in a `QThreadPool` (max 2 threads). The GUI wraps a function in a `Job`,
the job runs it in the background and sends the result back to the GUI thread with the
`done` or `failed` signal.

## Sequence: open, adjust, export

```mermaid
sequenceDiagram
    actor User
    participant W as MainWindow
    participant J as Job (thread pool)
    participant P as pipeline
    participant G as gainmap

    User->>W: Open / drop file
    W->>J: Job(load_raw)
    J->>P: load_raw(path)
    P->>G: read_gain_maps + apply_gain_maps
    P-->>J: linear 16-bit RGB + info
    J-->>W: done → _on_loaded
    W->>P: fit_background(small), auto_exposure(lin)
    W->>P: auto_params(lin)
    W->>W: set_params → schedule_render

    loop every slider change (debounced by a timer)
        User->>W: move a slider / quick adjustment
        W->>W: apply_macros(base, macros) → Params
        W->>J: Job(process, preview source, Params)
        J->>P: process(small or 100% crop)
        P-->>J: sRGB 16-bit
        J-->>W: done → _on_rendered → ImageView
    end

    User->>W: Export
    W->>J: Job(process full res + save_image)
    J->>P: process(lin) → save_image
    J-->>W: done → "Saved"
```

Only one render runs at a time. A change during rendering sets `pending` and a new render
starts as soon as the current one finishes.

## Activity: `pipeline.process`

```mermaid
flowchart TD
    A[linear uint16 RGB] --> B{bg_removal > 0?}
    B -- yes --> B1[divide by sky background model]
    B -- no --> C
    B1 --> C{black_point > 0?}
    C -- yes --> C1[linear chroma smoothing + subtract black point]
    C -- no --> D
    C1 --> D{smooth + night sky?}
    D -- yes --> D1[split into smooth glow + star layer]
    D -- no --> E
    D1 --> E[white balance + exposure]
    E --> F[highlight shoulder + sRGB gamma]
    F --> G[convert to Y / Cr / Cb]
    G --> H[luma denoise: non-local means]
    H --> I[chroma denoise: guided filter]
    I --> J[smoothing between stars]
    J --> K[shadows / highlights]
    K --> L[contrast S-curve]
    L --> M[sky structure]
    M --> N[clarity]
    N --> O[sharpening with mask]
    O --> P[suppress color noise in black sky]
    P --> Q[vibrance / saturation]
    Q --> R[sRGB uint16 RGB]
```
