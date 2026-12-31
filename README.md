# Portafolio técnico — Gastón A. Rovetta Benvenuto

Administración de sistemas Linux, automatización y cómputo científico verificable.
Montevideo, Uruguay — trabajo diario real sobre un servidor propio (workstation
AMD de 12 núcleos, 30 GB RAM, GPU doble), desarrollado con asistencia de IA
declarada (Devin CLI / agentes locales).

Este repositorio contiene **artefactos reales en producción**, copiados desde
sus ubicaciones operativas. No son ejemplos de tutorial: son los componentes que
mantienen seguro el sistema mientras corren cargas de cómputo científico.

## Estructura

### `guardias-recursos/` — Gestión segura de recursos (systemd + Python)

Sistema de protección de tres niveles para correr cargas pesadas sin tumbar el
escritorio ni el hardware:

- **`monitor.py`** — Guardián térmico/de RAM: detiene trabajos gestionados a
  80 °C o RAM disponible <20 %, reduce cuota a 75 °C. Publica política
  `ram-reserve-v1`. No mata servicios ajenos.
- **`batch_guard.py`** — Lanzador de trabajos por lotes vía `systemd-run`:
  afinidad a 2 CPUs, límites MemoryHigh 3G / MemoryMax 4G / SwapMax 1G en
  `mtm.slice`; trabajos >4 GiB van a `verify.slice` con la misma cobertura del
  guardián. Impide relanzamiento automático tras reinicio (BindsTo + epoch del
  controlador). Solo admite lanzamientos sin incidente activo, CPU <70 °C y
  RAM suficiente.
- **`resource_protocol.py`** — Protocolo de incidentes: estado persistente,
  bloqueo de cómputo ante incidente, cierre que exige causa/mitigación y
  umbrales verificados. Escrituras atómicas (tmp + fsync + rename).
- **`job_exit.py`** — Registro terminal de cada unidad (exit code, resultado,
  boot_id) para auditoría posterior.

### `unidades-systemd/` — Unidades en producción

`mtm-guard.service`, `mtm.slice`, `devin-daily.timer` (seguimiento diario
persistente a las 09:00), `devin-probe.path/.service` (cola de recibos de
agente con sandbox: red deshabilitada, escritura limitada), `devin-blackbox.service`.

### `busqueda-verificable/` — Cómputo científico reproducible

Campaña de descomposición de rango-13 del tensor de multiplicación GF(4⁶)
(subproblema de compilación de circuitos cuánticos):

- **`field.py`** — Aritmética GF(4⁶) pura en Python (sin dependencias).
- **`karatsuba15.py`** — Construcción Karatsuba de 15 términos, base del
  problema (objetivo: reducir a 13).
- **`lns_isotopy.py`** — Búsqueda local (LNS) + isotopías GL(6,GF(4)) con
  registro JSONL de cada evento, semillas fijas y detección de residual 0
  (verdad matemática, no aproximación).
- **`lns_walk.py`**, **`test_lns_isotopy.py`** — Caminatas y tests que
  verifican que el mejor global incluya residuales iniciales y de isotopía
  (bug real encontrado y corregido: el resumen reportaba 6 cuando el mínimo
  verdadero era 2).

## Qué demuestra

- systemd en producción: slices con cuotas, servicios, timers, paths.
- Python de infraestructura: escribo/mantengo herramientas de control, no solo
  scripts de una vez.
- Escrituras atómicas, estado persistente, reanudación explícita: nada se
  relanza solo tras un fallo.
- Auditoría antes que velocidad: cada corrida deja registro JSONL, tests, y
  separación estricta entre experimento interno y resultado público.
- Diagnóstico honesto: un bug de logging se documentó y corrigió antes de
  confiar en los números.

## Nota sobre asistencia de IA

El código fue desarrollado en colaboración con agentes de IA autorizados
(Devin CLI). La dirección, las decisiones de seguridad, la validación en
producción y el criterio de qué aceptar son del autor. Esta declaración es
intencional: el flujo "proponer → verificar → medir → registrar" es exactamente
el método que se ofrece como servicio.

Contacto: rovettabenvenutogaston@gmail.com ·
[LinkedIn](https://www.linkedin.com/in/gast%C3%B3n-rovetta-089081250)
