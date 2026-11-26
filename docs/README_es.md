# ami-data-quality — explicación técnica en español

Este documento explica **qué hace la herramienta y por qué está diseñada así**. La referencia completa
(instalación, opciones, salidas) está en el [README en inglés](../README.md) y el catálogo de reglas en
[validation_rules.md](validation_rules.md).

## 1. El problema

En una red AMI, los medidores envían sus perfiles a los concentradores (DCU) y estos al sistema central
(*head-end*). Los exportes que salen de ese sistema **no son mediciones limpias**:

- filas repetidas, idénticas o con algún metadato distinto (por ejemplo, el mismo medidor asociado a dos
  códigos de suministro);
- intervalos y días que faltan, y extractos cortados a mitad de día;
- valores codificados que parecen mediciones: una "tensión" de 1000 V con el relé abierto, o una
  frecuencia de 655,35 Hz (0xFFFF/100), que es la marca de "sin dato";
- registros acumulados que se reinician (cambio o reprogramación del medidor), que tienen picos
  aislados o que retroceden.

Un KPI de lectura calculado directamente sobre esos datos cuenta duplicados, días cortados y valores
imposibles sin avisar. La idea central del proyecto es **separar "se recibió una lectura" de "la lectura
es válida"** y dejar trazada cada decisión.

## 2. Principios de diseño

1. **Nunca se inventa una lectura.** Si no hay evidencia para elegir entre dos valores, el conflicto se
   conserva como tal.
2. **El valor original nunca se modifica**: `v_raw` guarda el texto exacto y `v` el valor validado.
3. **La calidad es por variable, no por fila.** Una tensión inválida no invalida la corriente ni la
   energía de la misma fila.
4. **Todo descarte deja rastro**: filas rechazadas con su contenido completo, tabla de incidencias con el
   valor observado, el límite aplicado y de dónde salió ese límite.
5. **Los parámetros son configuración, no código**: límites físicos, zona horaria, umbrales y nombres de
   columna.
6. **Determinismo**: las mismas entradas y la misma configuración producen los mismos archivos, byte a byte.

## 3. Convenciones de los datos

| Perfil | Rejilla | Qué significa la marca de tiempo |
|---|---|---|
| Perfil de intervalo (en DLMS, *load profile 1*) | 15 min | **inicio** del intervalo; el intervalo pertenece a la fecha local de su inicio |
| Perfil de registros (facturación diaria) | 1 por día | registro acumulado **leído a las 00:00**: la energía del día D es R(D+1) − R(D) |
| Perfil de instrumentación | 60 min | valores instantáneos en punto; las filas de :15/:30/:45 se conservan como `UNSLOTTED` |

**Zona horaria.** El número de intervalos de un día no es siempre 96: en `Europe/Madrid` o `Europe/Berlin`
el día del cambio de hora de primavera tiene 92 y el de otoño 100. La herramienta calcula los intervalos
esperados con la duración real del día local. En la hora repetida de otoño, dos filas del mismo medidor
con la misma hora son **dos intervalos distintos**, no un duplicado. En Perú (`America/Lima`) no hay cambio
de hora y siempre son 96.

## 4. Modelo de calidad

| Calidad | Significado | ¿Cuenta como válida? |
|---|---|---|
| `VALID` | supera todas las reglas | sí |
| `VALID_WITH_WARNING` | posible pero inusual (banda de calidad, potencia contratada superada, reinicio…) | sí |
| `SUSPECT` | hay una incoherencia, pero no se sabe qué dato está mal; o lo eligió una heurística | no |
| `INVALID` | imposible con los parámetros conocidos, valor codificado o evidencia de error | no |
| `NULL` / `NOT_SUPPORTED` | celda vacía / variable que ese medidor nunca envía | no |
| `CONFLICT` | duplicado con valores distintos sin resolver | no |

**Ejemplo (relé abierto).** La tensión trae el código 1000 → `INVALID`; la frecuencia vale 0 → `INVALID`;
la corriente no es 0 → `SUSPECT`, porque con el relé abierto debería ser 0, pero no sabemos si falla la
corriente o el estado del relé. La energía del perfil de intervalo no se ve afectada.

**Por qué 0 V es un aviso y no un error.** Una tensión de 0 V es físicamente posible durante un corte de
suministro. Invalidarla haría desaparecer interrupciones reales.

**Por qué no hay un centinela "≥ 65 535" en los registros.** Un registro acumulado puede superar
legítimamente 65 535 kWh en un cliente grande. Los códigos de "sin dato" se configuran como valores
exactos.

## 5. Duplicados y conflictos en registros acumulados

1. **Duplicado exacto.** Se conserva la primera fila (por archivo y número de fila) y el resto se rechaza
   con referencia a ella.
2. **Duplicado de metadatos.** Las mediciones son iguales (también numéricamente, 0,12 = 0,120), pero
   cambia otro campo. Se conserva una fila y se registran todos los valores observados. El suministro se
   resuelve aparte:
   - si el identificador es único, `UNIQUE`;
   - si lo indican los datos maestros, `MASTER_DATA`;
   - si es el único identificador presente en los otros perfiles para las mismas fechas, `CROSS_PROFILE`;
   - en otro caso, `SUPPLY_AMBIGUOUS`. "Aparece más días" se muestra como sugerencia, nunca como evidencia.
3. **Conflicto de valores** (dos lecturas distintas el mismo día):
   - Los candidatos son **filas completas recibidas**. Nunca se combina el total de una fila con el T1 de
     otra, porque esa combinación no la envió ningún medidor.
   - Las referencias (**anclas**) deben ser lecturas únicas y válidas del mismo tramo del registro (sin un
     reinicio entre medias), a 7 días o menos. **Nunca** sirve de ancla una lectura que salió de resolver
     otro conflicto: así un error no se propaga.
   - La monotonía (un acumulado no baja ni sube más de lo físicamente posible) solo **elimina**
     candidatos.
   - Si quedan varios, solo deciden la **energía del perfil de intervalo** (con margen de separación) o la
     **suma de tarifas**.
   - Sin evidencia, se mantiene `CONFLICT`. La ranura cuenta como recibida, pero no como válida.
   - Las heurísticas (interpolación, mediana) están desactivadas por defecto. Si se activan, eligen un
     candidato **realmente recibido**, nunca el número interpolado, y lo marcan `SUSPECT`.

## 6. Límites físicos

`P_max = fases · U_n · k_U · I_max / 1000` (kW), con k_U = 1,10 como margen de sobretensión. Es la potencia
aparente máxima, así que acota también la activa y la reactiva. A partir de ella:

- la energía máxima de un intervalo de 15 min es P_max · 0,25 h;
- el incremento máximo diario de un registro es P_max por las horas reales del día local (23, 24 o 25);
- la corriente máxima es I_max: por encima es un aviso y por encima de 1,5 · I_max, un error.

Los parámetros se buscan por medidor, luego suministro, luego grupo, luego un valor inferido y por
último el valor por defecto. `limits_source` indica la fuente **más débil** usada, para no presentar como
"del medidor" un límite que depende de un valor genérico. **Sin parámetros** solo se aplica un techo
absoluto configurable y una regla estadística robusta (mediana + 10 · MAD), que **solo genera avisos**.

## 7. Días de borde

Un extracto puede cortar el último día (por ejemplo, termina a las 00:00). Ese día no debe contarse como
"lectura baja", pero **una caída real de comunicación tampoco debe ocultarse**. Por eso:

- **`BORDER_CONFIRMED`**: primer o último día **con evidencia** de corte. Puede ser un manifiesto con la
  ventana pedida al sistema o el patrón estructural "toda la flota se detiene en la misma ranura, los
  datos son densos hasta ahí y el día vecino es normal". Es el único caso que se excluye del KPI de
  cabecera, y sigue apareciendo en la tabla diaria.
- **`BORDER_SUSPECTED`**: borde con cobertura baja pero sin esa evidencia. Se mantiene y se marca.
- **`FLEET_LOW_COVERAGE`**: cualquier otro día con cobertura baja. Se mantiene; `SIMULTANEOUS_STOP` si toda
  la flota se detuvo a la vez.

## 8. KPI

Tres niveles por ranura: **recibida**, **no nula** y **válida**. Con E(d) = ranuras esperadas del día y
M = medidores del grupo:

- `read_equiv = Σ no_nulas / E(d)`: es el mismo criterio que un KPI clásico basado en conteos;
- `valid_equiv = Σ válidas / E(d)`;
- `read_pct` y `valid_pct` son esos valores divididos entre M, en porcentaje.

Cada ranura cuenta como mucho una vez, así que los duplicados no pueden inflar el resultado.

El **modo legado** reproduce un KPI de conteo: divisor fijo 96 / 1 / 24, filas subhorarias contadas, días
de borde incluidos y medidores sin grupo descartados. La tabla `kpi_diff_legacy_vs_new_*.csv` explica
**cada** diferencia entre ambos modos por un motivo (`SUBHOURLY_ROWS`, `SERIES_FILTER`, `WINDOW`,
`UNMAPPED`, `EXPECTED_SLOTS`). El resto, `OTHER`, debe ser 0: si no lo es, hay un error en el código.

## 9. Cómo se ha validado

- **276 tests** con datos sintéticos generados dentro de cada test. Cada regla tiene su entrada, su
  resultado esperado, su código de calidad y su motivo.
- Un **dataset sintético de ejemplo** con 13 defectos documentados. Un test comprueba que cada uno se
  detecta con el código esperado y que **nada más** se marca como inválido.
- **Regresión** del modo legado y del nuevo mediante instantáneas *golden*, más tests de determinismo y de
  invarianza al orden de las filas.
- La cobertura de código (95–100 % por módulo) solo dice qué código se ejecutó; la validación funcional
  la dan los resultados esperados de los tests.
- Durante el desarrollo, el modo legado se comparó también, en local, con la implementación original a
  la que sustituye, medidor‑día a medidor‑día, usando datos no públicos. Ni esos datos ni sus resultados
  forman parte del repositorio.

## 10. Limitaciones

Las mismas que en el README en inglés: el significado de los códigos de estado del medidor no se
interpreta; del factor de potencia solo se comprueba el rango [0, 1]; los códigos de relé abierto y de
centinela son configurables y no universales; los límites físicos dependen de los datos de placa
configurados; la regla estadística es ruidosa en datos de 15 minutos; todavía no hay estimación de
huecos; los conflictos del perfil de intervalo aún no usan evidencia del perfil de registros;
`output_utc` está reservado pero no implementado; solo se ha probado un formato de exporte; y la
agregación por DCU o subestación solo se ha probado con datos sintéticos.

## 11. Glosario

| Término | Significado |
|---|---|
| AMI | *Advanced Metering Infrastructure*: medidores inteligentes, comunicaciones y sistema central |
| DCU | *Data Concentrator Unit*: concentrador que recoge los datos de los medidores de una zona |
| Head-end | sistema central que recoge los datos de los DCU y genera los exportes |
| DLMS/COSEM | estándar de comunicación y modelo de datos de los medidores (perfiles de carga, OBIS) |
| VEE | *Validation, Estimation and Editing*: práctica estándar de calidad de datos de medida. Esta herramienta cubre la **V** |
| Registro acumulado | contador de energía que solo crece (salvo reinicio o desbordamiento) |
| Ranura (*slot*) | posición de un intervalo en la rejilla del día (0…95 para 15 min) |
| MAD | desviación absoluta mediana, una medida de dispersión robusta frente a valores atípicos |

---

**Autor:** Brayam Martinez · **Licencia:** [MIT](../LICENSE) · Desarrollado con asistencia de IA (Claude).

Proyectos relacionados: [ami-meter-health-scoring](https://github.com/Bjohan97/ami-meter-health-scoring) ·
[ami-field-tools](https://github.com/Bjohan97/ami-field-tools)
