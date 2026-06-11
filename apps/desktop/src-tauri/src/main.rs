// Astra's native shell — a thin Tauri 2 frame around the web app.
// The daemon stays a separate process; this window is just her face.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    tauri::Builder::default()
        .run(tauri::generate_context!())
        .expect("error while running Astra");
}
