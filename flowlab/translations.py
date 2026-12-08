"""Spanish user-interface translation (Blender's i18n system).

The add-on is written in English. With Blender's interface language set to
Spanish (Preferences › Interface › Translation) every panel, property, enum
item, operator label and tooltip below is shown in Spanish.
"""
import bpy

# English source string -> Spanish. Interface labels, property names, enum items
# and tooltips share the default context "*".
_IFACE = {
    # panels
    "1 · Domain": "1 · Dominio",
    "2 · Objects": "2 · Objetos",
    "3 · Wind & climate": "3 · Viento y clima",
    "4 · Simulation": "4 · Simulación",
    "5 · Results": "5 · Resultados",
    # object roles
    "Role": "Rol",
    "None": "Ninguno",
    "Not part of the simulation": "No participa en la simulación",
    "Obstacle": "Obstáculo",
    "Solid: building, furniture, terrain…": "Sólido: edificio, mueble, terreno…",
    "Heat source": "Fuente de calor",
    "Solid with a fixed temperature or power": "Sólido con temperatura o potencia fija",
    "Fan": "Generador de corriente",
    "Volume that drives air (fan, supply vent)": "Volumen que impulsa aire (ventilador, impulsión)",
    "Probe": "Sonda",
    "Measurement point": "Punto de medida",
    "Closed volume": "Volumen cerrado",
    "Fill the interior (closed mesh). Disable for thin surfaces":
        "Rellenar el interior (malla cerrada). Desactivar para superficies finas",
    "Mode": "Modo",
    "Temperature": "Temperatura",
    "Surface at a fixed temperature": "Superficie a temperatura fija",
    "Power": "Potencia",
    "Total heat output": "Potencia térmica total emitida",
    "Surface temperature (°C)": "Temperatura superficial (°C)",
    "Power (W)": "Potencia (W)",
    "Speed (m/s)": "Velocidad (m/s)",
    "Direction": "Dirección",
    "Local object axis the fan blows towards": "Eje local del objeto hacia el que sopla",
    "Refinement": "Refinamiento",
    "Surface refinement level (snappyHexMesh)": "Nivel de refinamiento de superficie (snappyHexMesh)",
    # boundaries
    "Inlet": "Entrada",
    "Wind inflow with a velocity profile": "Entrada de viento con perfil de velocidad",
    "Outlet": "Salida",
    "Outflow at ambient pressure": "Salida a presión ambiente",
    "Wall": "Pared",
    "No-slip wall (ground, walls)": "Pared sin deslizamiento (suelo, muros)",
    "Slip": "Deslizante",
    "Frictionless boundary (sky, far sides)": "Contorno sin fricción (cielo, laterales lejanos)",
    "Normal to the local X axis of the domain": "Normal al eje X local del dominio",
    "Normal to the local Y axis of the domain": "Normal al eje Y local del dominio",
    "Horizontal (normal to Z)": "Horizontal (normal a Z)",
    "Ground": "Suelo",
    "Top": "Techo",
    "Boundaries": "Contornos",
    # visualisation objects
    "Slice": "Corte",
    "Streamlines": "Líneas de corriente",
    "Arrows": "Flechas",
    "Surface map": "Mapa en superficie",
    "Legend": "Leyenda",
    "Wind rose": "Rosa de vientos",
    "Axis": "Eje",
    "Position": "Posición",
    "Relative position inside the domain": "Posición relativa dentro del dominio",
    # domain
    "Domain": "Dominio",
    "Size": "Tamaño",
    "Outdoor (COST 732)": "Exterior (COST 732)",
    "5H upstream, 15H downstream, 5H sides and top": "5H barlovento, 15H sotavento, 5H laterales y techo",
    "Outdoor (compact)": "Exterior compacto",
    "3H / 8H / 3H: quick preview": "3H / 8H / 3H: vista previa rápida",
    "Indoor (fitted)": "Interior (ajustado)",
    "Box fitted to the selection: closed room": "Caja ajustada a la selección: habitación cerrada",
    "Align to wind": "Alinear al viento",
    "Point the domain X axis in the wind direction": "Orientar el eje X del dominio en la dirección del viento",
    "{nx}×{ny}×{nz} = {k}k cells · {h} m": "{nx}×{ny}×{nz} = {k}k celdas · {h} m",
    # wind and climate
    "Direction (from)": "Dirección (desde)",
    "Where the wind comes from, degrees clockwise from north (+Y)":
        "De dónde viene el viento, grados desde el norte (+Y) en sentido horario",
    "Reference speed": "Velocidad ref.",
    "Speed at the reference height (m/s)": "Velocidad a la altura de referencia (m/s)",
    "Reference height": "Altura ref.",
    "Profile": "Perfil",
    "Logarithmic": "Logarítmico",
    "Neutral atmospheric boundary layer": "Capa límite atmosférica neutra",
    "Power law": "Potencial",
    "Power law U·(z/zref)^α": "Ley potencial U·(z/zref)^α",
    "Uniform": "Uniforme",
    "Constant speed with height": "Velocidad constante con la altura",
    "Terrain": "Terreno",
    "Sea / water": "Mar / agua",
    "Open country": "Campo abierto",
    "Crops, hedges": "Cultivos, setos",
    "Suburban": "Suburbano",
    "Dense urban": "Urbano denso",
    "Aerodynamic roughness length (m)": "Longitud de rugosidad aerodinámica (m)",
    "Thermal": "Térmico",
    "Solve temperature and buoyancy (warm air rises)": "Resolver temperatura y flotación (aire caliente sube)",
    "Ambient T (°C)": "T ambiente (°C)",
    "File": "Archivo",
    "EPW weather file or CSV with wind data": "Archivo climático EPW o CSV con viento",
    "Month from": "Mes desde",
    "Hour from": "Hora desde",
    "to": "hasta",
    "Weather data (EPW / CSV)": "Datos climáticos (EPW / CSV)",
    "Prevailing: {d}° ({f}%), {v} m/s": "Dominante: {d}° ({f}%), {v} m/s",
    "Mean {m} m/s · P90 {p} m/s": "Media {m} m/s · P90 {p} m/s",
    "Mean T {m} °C · max {x} °C": "T media {m} °C · máx {x} °C",
    "Prevailing": "Dominante",
    "Hot": "Calor",
    "Prevailing wind": "Viento dominante",
    "Prevailing direction with its mean speed": "Dirección dominante con su velocidad media",
    "Strong wind (P90)": "Viento fuerte (P90)",
    "Prevailing direction with the 90th percentile speed": "Dirección dominante con la velocidad del percentil 90",
    "Prevailing direction, mean speed and maximum temperature": "Dominante, velocidad media y temperatura máxima",
    # solver
    "Backend": "Motor",
    "Fast (built-in)": "Rápido (integrado)",
    "Built-in numpy solver: seconds to minutes, indicative": "Solver propio en numpy: segundos-minutos, orientativo",
    "Full RANS case for OpenFOAM Foundation 11+": "Caso completo RANS para OpenFOAM Foundation 11+",
    "Resolution": "Resolución",
    "Cells along the longest side of the domain": "Celdas en el lado más largo del dominio",
    "Flow-throughs": "Pasadas de flujo",
    "Simulated time = flow-throughs × length / speed": "Tiempo simulado = pasadas × longitud / velocidad",
    "Duration (s)": "Duración (s)",
    "Simulated time when there is no wind inlet": "Tiempo simulado si no hay entrada de viento",
    "Turbulent mixing": "Mezcla turbulenta",
    "Turbulent viscosity / diffusivity (m²/s)": "Viscosidad / difusividad turbulenta (m²/s)",
    "Average last": "Promediar último",
    "Live preview": "Vista en vivo",
    "Update slices while the solver runs": "Actualizar cortes mientras calcula",
    "Results": "Resultados",
    "Case folder": "Carpeta del caso",
    "Empty = next to the .blend (flowlab_openfoam)": "Vacío = junto al .blend (flowlab_openfoam)",
    "Base cell": "Celda base",
    "blockMesh cell size (0 = from resolution)": "Tamaño de celda de blockMesh (0 = según resolución)",
    "Iterations": "Iteraciones",
    "Turbulence": "Turbulencia",
    "Realizable k-ε": "k-ε realizable",
    "Processors": "Procesadores",
    # results
    "Field": "Campo",
    "Speed |U|": "Velocidad |U|",
    "Velocity magnitude (m/s)": "Módulo de la velocidad (m/s)",
    "U/Uref ratio": "Ratio U/Uref",
    "Speed relative to the reference speed": "Velocidad relativa a la velocidad de referencia",
    "World X component (m/s)": "Componente X mundial (m/s)",
    "World Y component (m/s)": "Componente Y mundial (m/s)",
    "Vertical component (m/s)": "Componente vertical (m/s)",
    "Pressure": "Presión",
    "Relative pressure (Pa)": "Presión relativa (Pa)",
    "Air temperature (°C)": "Temperatura del aire (°C)",
    "Colormap": "Colores",
    "Auto range": "Rango auto",
    "Min": "Mín",
    "Max": "Máx",
    "Lines": "Líneas",
    "Seeds": "Origen",
    "Grid of seeds on the inlet face": "Rejilla de semillas en la cara de entrada",
    "Selected object": "Objeto seleccionado",
    "Vertices of the active object as seeds": "Vértices del objeto activo como semillas",
    "Random": "Aleatorio",
    "Seeds scattered through the air of the domain": "Semillas repartidas por el aire del dominio",
    "Max height": "Altura máx.",
    "Fraction of the domain height that gets seeds": "Fracción de la altura del dominio con semillas",
    "Thickness": "Grosor",
    "Tube radius in cells": "Radio del tubo en celdas",
    "Spacing": "Separación",
    "Every N cells": "Cada N celdas",
    "Length in cells": "Longitud en celdas",
    "No results": "Sin resultados",
    "No results yet": "Sin resultados todavía",
    "Result has no temperature": "Resultado sin temperatura",
    "Probes": "Sondas",
    "Backend: {b} · t = {t}": "Motor: {b} · t = {t}",
    "outside the domain": "fuera del dominio",
    "inside a solid": "dentro de sólido",
    "Enable 'Thermal' in Wind & climate": "Activa 'Térmico' en Viento y clima",
    "Closed mesh: air flows through it": "Malla cerrada: el aire la atraviesa",
    # preferences
    "OpenFOAM bashrc": "bashrc de OpenFOAM",
    "Environment script sourced before running (empty if OpenFOAM is already on PATH)":
        "Script de entorno a cargar antes de ejecutar (vacío si ya está en el PATH)",
    "Run in WSL": "Ejecutar en WSL",
    "Windows: launch OpenFOAM inside WSL": "Windows: lanzar OpenFOAM dentro de WSL",
    "Requires OpenFOAM Foundation 11+ (foamRun). Written for v13.":
        "Requiere OpenFOAM Foundation 11+ (foamRun). Probado para la v13.",
    # operator tooltips
    "Create the simulation box around the selected objects (or every obstacle) and align it to the wind":
        "Crea la caja de simulación alrededor de los objetos seleccionados (o de todos los obstáculos) "
        "y la orienta al viento",
    "Assign the role to the selected objects": "Asigna el rol a los objetos seleccionados",
    "Create a measurement point at the 3D cursor": "Crea un punto de medida en el cursor 3D",
    "Run the built-in solver (ESC or Stop to stop it)": "Ejecuta el solver integrado (ESC o Detener para parar)",
    "Stop the running simulation (the built-in solver keeps what it computed)":
        "Detiene la simulación en curso (el integrado guarda lo calculado)",
    "Write the OpenFOAM case (blockMesh + snappyHexMesh + foamRun) without running it":
        "Genera el caso OpenFOAM (blockMesh + snappyHexMesh + foamRun) sin ejecutarlo",
    "Write the case, run Allrun in the background and import the results when it ends":
        "Escribe el caso, lanza Allrun en segundo plano e importa los resultados al terminar",
    "Read the latest time of the OpenFOAM case (ASCII) into the result grid":
        "Lee el último tiempo del caso OpenFOAM (ASCII) y lo pasa a la rejilla de resultados",
    "Open the OpenFOAM case folder": "Abre la carpeta del caso OpenFOAM",
    "Plane coloured by the chosen field. Drag 'Position' in the panel to move it":
        "Plano coloreado con el campo elegido. Mueve 'Posición' en el panel para desplazarlo",
    "Velocity vectors on a plane": "Vectores de velocidad sobre un plano",
    "Trace streamlines (tubes with pulses animated by frame)":
        "Traza líneas de corriente (tubos con pulsos animados por fotograma)",
    "Colour a copy of the selected objects with the field next to their surface":
        "Colorea una copia de los objetos seleccionados con el campo junto a su superficie",
    "Colour bar with the current range": "Barra de colores con el rango actual",
    "Recompute colours and geometry of every visualisation":
        "Recalcula colores y geometría de todas las visualizaciones",
    "Delete slices, streamlines, arrows, maps and legend (results are kept)":
        "Elimina cortes, líneas, flechas, mapas y leyenda (los resultados se conservan)",
    "Read the weather file and compute the wind rose of the period":
        "Lee el archivo climático y calcula la rosa de vientos del periodo",
    "Copy wind direction, speed and temperature to the simulation":
        "Copia dirección, velocidad y temperatura del clima a la simulación",
    "Create a 3D wind rose (petal = where the wind comes from, colour = speed)":
        "Crea una rosa de vientos 3D (pétalo = de dónde viene el viento, color = velocidad)",
}

# Operator labels (buttons) use the "Operator" context.
_OPERATOR = {
    "Create / fit domain": "Crear / ajustar dominio",
    "Set role": "Asignar rol",
    "Add probe": "Añadir sonda",
    "Simulate": "Simular",
    "Stop": "Detener",
    "Write case": "Escribir caso",
    "Run OpenFOAM": "Ejecutar OpenFOAM",
    "Import results": "Importar resultados",
    "Open folder": "Abrir carpeta",
    "Slice": "Corte",
    "Arrows": "Flechas",
    "Streamlines": "Líneas de corriente",
    "Surface map": "Mapa en superficie",
    "Legend": "Leyenda",
    "Refresh": "Actualizar",
    "Clear visualisations": "Borrar visualizaciones",
    "Analyse weather": "Analizar clima",
    "Use in simulation": "Usar en simulación",
    "Draw wind rose": "Dibujar rosa de vientos",
    "Prevailing": "Dominante",
    "Hot": "Calor",
}


def translation_dict():
    """{locale: {(context, msgid): translation}} for bpy.app.translations.register."""
    es = {("*", k): v for k, v in _IFACE.items()}
    es.update({("Operator", k): v for k, v in _OPERATOR.items()})
    return {"es": es, "es_ES": dict(es)}


def register():
    bpy.app.translations.register(__package__, translation_dict())


def unregister():
    bpy.app.translations.unregister(__package__)
