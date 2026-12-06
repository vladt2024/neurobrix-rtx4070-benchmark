"""Mide el consumo de la GPU mientras NeuroBrix genera texto e imagenes."""
import argparse, csv, os, random, statistics, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path

LLM = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TEMAS = ["the sea", "a robot", "an old city", "solar energy", "a train", "the desert", "music", "a storm"]
TAREAS = ["Write a story about", "Explain in detail", "Write an essay about", "Describe"]
ESCENAS = ["a harbor", "a mountain village", "a futuristic city", "a forest", "a lighthouse", "a market"]
ESTILOS = ["at sunset", "at night", "in the rain", "in winter", "oil painting", "photorealistic"]

muestras = []   # (t, vatios, uso %, temp C, VRAM MiB)
fase = "inicio"

def muestrear(proc, writer, fichero):
    for linea in proc.stdout:
        try:
            w, uso, temp, mem = (float(x) for x in linea.split(","))
        except ValueError:
            continue
        t = time.time()
        muestras.append((t, w, uso, temp, mem))
        writer.writerow([datetime.fromtimestamp(t).isoformat(timespec="milliseconds"), fase, w, uso, temp, mem])
        fichero.flush()

def resumen(t0, t1):
    m = [x for x in muestras if t0 <= x[0] <= t1]
    if not m:
        return None
    media = statistics.mean(x[1] for x in m)
    return {"segundos": round(t1 - t0, 2), "w_media": round(media, 1), "w_max": max(x[1] for x in m),
            "wh": round(media * (t1 - t0) / 3600, 4), "uso_media": round(statistics.mean(x[2] for x in m), 1),
            "temp_max": max(x[3] for x in m), "vram_max_mib": max(x[4] for x in m)}

def extraer_texto(log):
    lineas = log.splitlines()
    for n, linea in enumerate(lineas):
        if linea.startswith("Using the running daemon"):
            return "\n".join(lineas[n + 1:]).strip()
    return "\n".join(x for x in lineas if not x.startswith(("[", "Serving "))).strip()

def main():
    global fase
    p = argparse.ArgumentParser()
    p.add_argument("--sana", required=True, help="nombre del modelo Sana importado")
    p.add_argument("-n", type=int, default=20, help="repeticiones por modelo")
    p.add_argument("--reposo", type=int, default=120, help="segundos de reposo inicial")
    p.add_argument("--pausa", type=int, default=5)
    p.add_argument("--temp-max", type=float, default=85)
    p.add_argument("--encadenar", action="store_true", help="Sana pinta el texto que escribe TinyLlama")
    a = p.parse_args()

    out = Path("resultados_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    random.seed(42)  # mismos prompts en cada ejecucion
    f_m = open(out / "muestras.csv", "w", newline="", encoding="utf-8")
    wm = csv.writer(f_m)
    wm.writerow(["hora", "fase", "vatios", "uso_pct", "temp_c", "vram_mib"])
    smi = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=power.draw,utilization.gpu,temperature.gpu,memory.used",
                            "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
    threading.Thread(target=muestrear, args=(smi, wm, f_m), daemon=True).start()

    campos = ["modelo", "vuelta", "calentamiento", "codigo", "prompt", "segundos", "w_media", "w_max",
              "wh", "uso_media", "temp_max", "vram_max_mib"]
    filas = []
    f_r = open(out / "vueltas.csv", "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(f_r, fieldnames=campos)
    wr.writeheader()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    def parar():  # descarga el modelo que quede cargado en el daemon
        subprocess.run(["neurobrix", "stop"], env=env)
        time.sleep(10)

    try:
        parar()
        fase = "reposo"
        print(f"Reposo {a.reposo} s. No toques el PC.")
        t0 = time.time(); time.sleep(a.reposo)
        reposo = resumen(t0, time.time())
        if not reposo:
            sys.exit("nvidia-smi no devuelve datos. Abortado.")
        fallos = {"tinyllama": 0, "sana": 0}
        textos = {}  # vuelta -> descripcion escrita por TinyLlama

        def vuelta(nombre, i):
            global fase
            if nombre == "tinyllama":
                if a.encadenar:
                    prompt = (f"Describe in one short sentence a picture of {random.choice(ESCENAS)} "
                              f"{random.choice(ESTILOS)}.")
                    tokens = "60"
                else:
                    prompt = f"{random.choice(TAREAS)} {random.choice(TEMAS)}."
                    tokens = "512"
                salida = out / f"texto_{i:02}.txt"
                cmd = ["neurobrix", "run", "--model", LLM, "--prompt", prompt,
                       "--max-tokens", tokens, "--temperature", "0.8"]
            else:
                if a.encadenar:
                    prompt = textos.get(i)
                    if not prompt:
                        print(f"  Sin texto de TinyLlama para la vuelta {i}, no genero imagen.")
                        return
                else:
                    prompt = f"{random.choice(ESCENAS)} {random.choice(ESTILOS)}"
                cmd = ["neurobrix", "run", "--model", a.sana, "--prompt", prompt, "--steps", "20",
                       "--height", "1024", "--width", "1024", "--seed", str(1000 + i),
                       "--output", str(out / f"imagen_{i:02}.png")]
            fase = f"{nombre}_{i}"
            print(f"[{nombre} {i}/{a.n}] {prompt}", flush=True)
            t0 = time.time()
            with open(out / f"log_{nombre}_{i:02}.txt", "w", encoding="utf-8") as log:
                codigo = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            r = resumen(t0, time.time()) or {}
            if nombre == "tinyllama" and codigo == 0:
                # NeuroBrix imprime el texto en pantalla (queda en el log), no en --output
                texto = extraer_texto((out / f"log_{nombre}_{i:02}.txt").read_text(encoding="utf-8", errors="replace"))
                salida.write_text(texto, encoding="utf-8")
                textos[i] = " ".join(texto.split())[:300]  # una sola linea y recortada
            fila = {"modelo": nombre, "vuelta": i, "calentamiento": int(i == 0), "codigo": codigo, "prompt": prompt, **r}
            filas.append(fila); wr.writerow(fila); f_r.flush()
            fallos[nombre] = fallos[nombre] + 1 if codigo else 0
            if codigo:
                print(f"  ERROR {codigo}: mira log_{nombre}_{i:02}.txt")
            if fallos[nombre] == 3:
                sys.exit(f"3 fallos seguidos en {nombre}. Abortado.")
            if r.get("temp_max", 0) >= a.temp_max:
                sys.exit("Temperatura demasiado alta. Abortado.")
            fase = "pausa"; time.sleep(a.pausa)

        if a.encadenar:  # texto -> imagen; se descarga cada modelo para no sumar VRAM
            for i in range(a.n + 1):  # la vuelta 0 es calentamiento
                for nombre in ("tinyllama", "sana"):
                    vuelta(nombre, i)
                    fase = "cambio"
                    parar()
        else:
            for nombre in ("tinyllama", "sana"):
                fase = "cambio"
                parar()
                for i in range(a.n + 1):
                    vuelta(nombre, i)
    finally:
        subprocess.run(["neurobrix", "stop"], env=env)
        smi.terminate()

    lineas = [f"Reposo: {reposo['w_media']} W"]
    for nombre in ("tinyllama", "sana"):
        ok = [f for f in filas if f["modelo"] == nombre and not f["calentamiento"] and f["codigo"] == 0 and "wh" in f]
        if not ok:
            lineas.append(f"{nombre}: sin vueltas validas"); continue
        lineas.append(f"{nombre}: {len(ok)} vueltas validas")
        for k in ("segundos", "w_media", "w_max", "wh"):
            v = [f[k] for f in ok]
            d = statistics.stdev(v) if len(v) > 1 else 0
            lineas.append(f"  {k}: media {statistics.mean(v):.4f}, desviacion {d:.4f}")
    texto = "\n".join(lineas)
    (out / "resumen.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto + f"\n\nResultados en {out}")

if __name__ == "__main__":
    main()
