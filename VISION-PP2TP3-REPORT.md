# Item 26 — Qwen INT8 visión, PP2 × TP3

## Fuente y alcance

- Base de trabajo y tip del motor, sin rebase: `qe-pptp-img` / `5f053bdf43c2ace36e7cb6a28682c5867bff67ac` (1.3.6); ancestro común con el main usado en el intento anterior: `dd6b8b0f81d405c8660cb20632935091b8f0d98c`.
- El intento anterior quedó aparte en `vision/pptp-int8-v2` / `9db874d2bfac7157a89dca445ca139e1ecb6b693` con cambios locales y un build fallido; el contexto de build de este item sale de `git archive`, no de ese árbol.
- El artefacto existente `qengine:vision-m3-r3-7dd6387-20261212` (`sha256:e3cb809a30688ab28236cb89bf0be129074c749566a625ccacdd947974bf0137`) usa motor `7dd638784beb45caeee66abebc33cbee7d2d9d8f` y overlay de visión `5f831a9211dfa42f4c48f9004bbe035fd54d7438`; su `server/engine.py` conserva el rechazo de visión PPTP. No es sustituto del par motor/servidor de `5f053bd`. La campaña de noviembre documenta el fallo de montar solo el `.so` (`tmp-pptp/FLIP-cur.md:19-21`).
- Huellas del artefacto descartado, leídas con `--runtime=runc --network=none`: `libqflash.so` `97a3deb657eba2ba43f67294b3516c0a77275bf01e24e560e7fa9be5d7696640`; `server/engine.py` `979751e08851e313f906887687168f128d52d0d1b548300b398156bdf39b23d2`.

## Windows CPU

- MSVC 18.7 x64, desde fuentes de `git archive qe-pptp-img`: `cl /nologo /std:c++17 /EHsc /I src pp2tp3.cpp && pp2tp3.exe`. PASS: mapa `0,1,2|3,4,5`, rechazo de índice duplicado, visión opt-in y límite inclusivo de la guarda de prefijo. Funciones reales: `src/flash/pp_plan.h:229,707,726` en el tip de campaña.
- `qfn_pp_plan_unit` no compila de fábrica con MSVC por `setenv` / `unsetenv` (`tests/qfn_pp_plan_unit.cpp:258-265`). Con cabecera temporal inyectada vía `/I . /FIposix-env.h` para adaptar esas llamadas a `_putenv_s`, el test existente dio `QFN-PP-PLAN-UNIT: PASS`. Sin cambios de motor o test en el tip.

## Lanzador y ventana

- `tools/launch-qfn-int8-pp2tp3.sh`: preflight por defecto (solo lectura), comprueba archivos del modelo, tag/revisión, puertos y nombre. `launch` exige confirmación interactiva, arranca por ID de imagen y no hace pull, stop, reemplazo ni rollback. `tools/QEngine-INT8-PP2TP3.desktop`: entrada para abrir `launch` en terminal, no instalada.
- Mapa de índices visibles `0,1,2|3,4,5` sobre `QE_DEVICES=3,4,5,2,0,1` (`server/run.sh:14-19`, `src/flash/flash_pp.cpp:1652`); grupos físicos `3,4,5` y `2,0,1`. Conserva los valores KV del soak 1.3.6, con 262144 de contexto. `cuda:3` coloca el encoder en el primer rank de la segunda etapa; margen VRAM pendiente de ventana. Visión requiere `QE_PPTP_IMG=1` en servidor y motor (`server/engine.py:206-208`, `src/flash/flash_capi.cpp:3967,3995`). `server/vision.py:73-77` ya usa el sidecar plano que existe en el rig.
- `bash -n` OK y `desktop-file-validate` OK. `ss` y `docker ps` en el rig mostraron 8000/9393 ocupados por `qengine-dsv4-tp6`. No se inició ni se detuvo ningún servicio ni se pidió un dispositivo GPU.
- Después de revisión independiente, el operador instala ambos archivos en el rig, comprueba los puertos y que las seis GPU estén libres tras una transición autorizada por separado. Luego ejecuta `bash ~/bin/launch-qfn-int8-pp2tp3.sh preflight` y abre el `.desktop`; no usar el lanzador para desplazar DeepSeek. En la ventana, verificar el banner, dos etapas de tres ranks, encoder, límites de KV/RAM y una respuesta multimodal sin degradación. Validar reuse tras la última fila de imagen; no inferir estabilidad de los tests CPU.
- Recuperación autorizada por separado: identificar por `docker inspect` el ID del contenedor candidato `qengine-qfn-int8-pp2tp3-vision` y comprobar que su `.Image` es el ID LF de abajo. Detener solo ese ID con `docker stop <ID-candidato>`; conservar el contenedor y su caché. Si procede restaurar DeepSeek, usar `docker start <ID-DeepSeek-anotado-antes-de-la-ventana>`. No hay borrado automático, `docker rm`, `prune` ni parada por patrón.

## Imagen amd64/sm_86 y corrección LF

El revisor reprodujo `bash\r` y `pipefail` inválido en la imagen original. **No arrancar** `qengine:vision-pp2tp3-5f053bd` (`sha256:bf6786a1fea09f15c463b77401cd3b5db1bb59237531ed2f061c05b12a575328`); se conserva solo como base local para reutilizar sus capas CUDA/Python.

Desde este repo (Bash, Python 3), generar el contexto verificando LF antes de transmitirlo. `tools/qfn-pp2tp3-lf-context.py` usa `git -c core.autocrlf=false archive` del tip fijado, rechaza CR en Dockerfile y scripts, y extrae el entrypoint del Dockerfile de campaña. El overlay solo copia `server/` y el entrypoint; no recompila CUDA.

```bash
set -e
python tools/qfn-pp2tp3-lf-context.py > qfn-lf-context.tar
ssh -o BatchMode=yes cristian@192.168.1.133 '
  set -eu
  test "$(docker image inspect -f "{{.Id}}" qengine:vision-pp2tp3-5f053bd)" = sha256:bf6786a1fea09f15c463b77401cd3b5db1bb59237531ed2f061c05b12a575328
  docker build --network=none --platform linux/amd64 -t qengine:vision-pp2tp3-5f053bd-lf -
' < qfn-lf-context.tar
```

Imagen resultante en el rig: `qengine:vision-pp2tp3-5f053bd-lf`, ID `sha256:bc5d32129c0f65d02f7ede0bd2790697bafc95041bfccd1486bd43d9b551309a`, `linux/amd64`, revisión `5f053bdf43c2ace36e7cb6a28682c5867bff67ac`. El lanzador exige ese ID además de la revisión: un rebuild con un ID distinto se vuelve a revisar antes de cambiar el pin.

| Archivo | SHA256 |
|---|---|
| `/usr/local/bin/qengine-entrypoint` | `4ca725bfbf08375680c40c3ac2a2793ea11016631f3ea2584fbaa6ba3dabafae` |
| `/app/server/run.sh` | `07e9694087fd96e5527cb94bc2f27b55e0377a20ead05cb683c63af642194eb4` |
| `/app/server/engine.py` | `91a97029f9f0d6c3122987fe5fb58162e69b9b5d6c82dda93195131a45a8b49d` |
| `/app/build/libqflash.so` (idéntico al original) | `3b3eb09ce360434300dd0e70616ed55462cf9ade7d7ba9796d2b44ddeee70e85` |
| `tools/launch-qfn-int8-pp2tp3.sh` | `b9ff133ee17fb7485659134184871541ceda06b345c33f29769aa2baf5c37986` |
| `tools/QEngine-INT8-PP2TP3.desktop` | `5625f2f3a600ccf5a857ed8a531e50cbb70d795f4297ba59646a9a8bb9c541d9` |

- En la base original, `cuobjdump -lelf libqflash.so` mostró solo `sm_86`. SHA compilado y `qe_build.txt` coincidieron con la revisión; `ldd` no mostró faltantes con `libcuda.so.1` del rig montado en solo lectura.
- Pruebas de la imagen LF con `docker run --rm --pull never --runtime=runc --network=none`: sin CR en los scripts y `bash -n` OK. Con un modelo ausente, el entrypoint salió 1 con `model not found`; con `config.json` mínimo y `QE_FETCH_ASSETS=0`, llegó por `run.sh` al banner `QEngine 1.3.6 (build 5f053bd)` y salió 1 al validar `tokenizer.json` ausente. Ambos eran rechazos esperados antes de cargar el motor. `--rm` solo retiró los contenedores efímeros creados por estas pruebas.
- El preflight de solo lectura con el pin LF salió 1 por puertos 8000/9393 ocupados; `qengine-dsv4-tp6` seguía activo. No se instaló el lanzador ni se abrió la ventana GPU.

## Ventana autorizada — PASS

- Instalados `~/bin/launch-qfn-int8-pp2tp3.sh` y `~/Escritorio/QEngine-INT8-PP2TP3.desktop`, modo 0755, las huellas de arriba. Se detuvo solo `qengine-dsv4-tp6` (`bc27cacb923db2f6ec28234f3c6366e57980f7118c65549d9a4370eeb3ab7066`); sin borrados.
- Qwen quedó activo en `:8000`, contenedor `e108e391dcdbffa509a5cd5d49553ec62b9ff6da47db8f7e00a671b787d21ceb`. `/health` volvió a pasar después de las sondas. Boot: `GPU0+GPU1+GPU2 0-24, GPU3+GPU4+GPU5 25-47`, `native W8 experts … stride 998400`, `vision encoder on cuda:3 in 3.5s`.
- API: texto devolvió `4` (24 tokens de prompt); PNG rojo 640×400 enviado como `image_url` devolvió `Red` (268 tokens de prompt). Evidencia: `/home/cristian/qfn-pp2tp3-window.wKnQweHw/{window.log,boot.log,text.json,image.json,models.json,red.png,result}`.
- La unidad de usuario `qfn-pp2tp3-window-wKnQweHw.service` (Linger=yes) terminó en 3m28s, exit 0. La transición y su recuperación por ID estaban fuera de la sesión SSH. No se disparó la recuperación porque las comprobaciones pasaron.
