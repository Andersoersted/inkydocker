//! JPEG-only candidate. Compiled separately from the gateway and device.
use cpu_time::ProcessTime;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer, images::Image};
use image::{DynamicImage, ImageDecoder, ImageReader};
use jpeg_encoder::{ChromaSubsamplingMethod, ColorType, Encoder, SamplingFactor};
use std::{env, error::Error, fs, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn render(path: &str) -> Result<Vec<u8>> {
    let mut decoder = ImageReader::open(path)?.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let rgb = image.into_rgb8();
    assert_eq!(rgb.dimensions(), (4000, 3000));
    let src = Image::from_vec_u8(4000, 3000, rgb.into_raw(), PixelType::U8x3)?;
    let mut dst = Image::new(800, 480, PixelType::U8x3);
    let options = ResizeOptions::new()
        .crop(0., 300., 4000., 2400.)
        .resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    Resizer::new().resize(&src, &mut dst, &options)?;

    let mut bytes = vec![];
    let mut encoder = Encoder::new(&mut bytes, 95);
    encoder.set_sampling_factor(SamplingFactor::R_4_2_0);
    // Match libjpeg's box-average chroma reduction instead of point sampling.
    encoder.set_chroma_subsampling_method(ChromaSubsamplingMethod::Average);
    encoder.encode(dst.buffer(), 800, 480, ColorType::Rgb)?;
    Ok(bytes)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 4 {
        return Err("Usage: inky-render-bench input.jpg output.jpg iterations".into());
    }
    let iterations: usize = args[3].parse()?;
    for iteration in 0..iterations {
        let start = Instant::now();
        let cpu = ProcessTime::now();
        let jpeg = render(&args[1])?;
        let cpu_ns = cpu.elapsed().as_nanos();
        let wall_ns = start.elapsed().as_nanos();
        println!("{wall_ns} {cpu_ns}");
        // Like the Python driver, persist just the last output for comparison.
        if iteration == iterations - 1 {
            fs::write(&args[2], &jpeg)?;
        }
    }
    Ok(())
}
