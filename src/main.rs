//! kyukancho: Qwen3-TTS-12Hz on CUDA GPUs.
mod audio;
mod codec;
mod dev;
mod gpu;
mod json;
mod narrate;
mod st;
mod talker;
mod tok;
mod voice;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        None => Err(narrate::USAGE.into()),
        Some("dev") => dev::main(&args[1..]),
        Some(_) => narrate::main(&args),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
