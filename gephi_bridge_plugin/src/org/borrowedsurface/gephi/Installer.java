package org.borrowedsurface.gephi;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.awt.Color;
import java.awt.Font;
import java.awt.font.FontRenderContext;
import java.awt.geom.Rectangle2D;
import java.beans.PropertyChangeEvent;
import java.beans.PropertyChangeListener;
import java.beans.PropertyEditor;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.lang.reflect.Array;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.HashMap;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import java.util.Set;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import org.gephi.appearance.api.AppearanceController;
import org.gephi.appearance.api.AppearanceModel;
import org.gephi.appearance.api.AttributeFunction;
import org.gephi.appearance.api.Function;
import org.gephi.appearance.api.PartitionFunction;
import org.gephi.appearance.api.RankingFunction;
import org.gephi.filters.api.FilterController;
import org.gephi.filters.api.FilterModel;
import org.gephi.filters.api.Query;
import org.gephi.filters.spi.Filter;
import org.gephi.filters.spi.FilterBuilder;
import org.gephi.filters.spi.FilterProperty;
import org.gephi.graph.api.Edge;
import org.gephi.graph.api.Column;
import org.gephi.graph.api.Graph;
import org.gephi.graph.api.GraphController;
import org.gephi.graph.api.GraphModel;
import org.gephi.graph.api.GraphObserver;
import org.gephi.graph.api.Node;
import org.gephi.layout.api.LayoutController;
import org.gephi.layout.api.LayoutModel;
import org.gephi.layout.spi.Layout;
import org.gephi.layout.spi.LayoutBuilder;
import org.gephi.layout.spi.LayoutProperty;
import org.gephi.project.api.ProjectController;
import org.gephi.project.api.Workspace;
import org.gephi.project.api.WorkspaceListener;
import org.gephi.visualization.api.VisualizationController;
import org.gephi.visualization.api.EdgeColorMode;
import org.gephi.visualization.api.LabelColorMode;
import org.gephi.visualization.api.LabelSizeMode;
import org.gephi.visualization.api.VisualizationEvent;
import org.gephi.visualization.api.VisualizationEventListener;
import org.gephi.visualization.api.VisualizationModel;
import org.gephi.statistics.api.StatisticsController;
import org.gephi.statistics.plugin.ClusteringCoefficient;
import org.gephi.statistics.plugin.GraphDistance;
import org.gephi.statistics.plugin.Modularity;
import org.gephi.statistics.plugin.PageRank;
import org.openide.modules.ModuleInstall;
import org.openide.awt.StatusDisplayer;
import org.openide.util.Lookup;

public class Installer extends ModuleInstall {
    private static final DateTimeFormatter TIME_FORMAT = DateTimeFormatter.ISO_LOCAL_DATE_TIME;
    private ScheduledExecutorService executor;
    private ScheduledExecutorService interactionExecutor;
    private BridgeWriter writer;
    private Workspace activeWorkspace;
    private GraphObserver graphObserver;
    private LayoutModel layoutModel;
    private PropertyChangeListener layoutListener;
    private final Gson gson = new Gson();
    private Path commandPath;
    private final Set<String> processedCommandIds = new HashSet<>();
    private Map<String, Integer> previousCommandNodeColors = new HashMap<>();
    private Map<String, Integer> previousCommandEdgeColors = new HashMap<>();
    private EdgeColorMode previousCommandEdgeColorMode;
    private boolean commandColorUndoAvailable = false;
    private Map<String, NodeState> previousNodes = new HashMap<>();
    private Map<String, EdgeState> previousEdges = new HashMap<>();
    private String selectedLayout = "";
    private List<Map<String, Object>> layoutSchemaCache = new ArrayList<>();
    private List<String> previousSelection = new ArrayList<>();
    private String previousFilterState = "";
    private boolean crossPartitionFocusEnabled = false;
    private boolean priorityNodeLabelsEnabled = false;
    private boolean semanticLegendEnabled = false;
    private boolean semanticLegendShown = false;
    private Node citationHoverNode;
    private float citationHoverOriginalTextSize = 1.0f;
    private boolean citationHoverOriginalVisible;
    private LabelSizeMode citationHoverOriginalSizeMode;
    private float citationHoverOriginalScale = 1.0f;
    private Font citationHoverOriginalFont;
    private Column[] citationHoverOriginalColumns;
    private boolean citationHoverOriginalHideNonSelected;
    private VisualizationEventListener citationNodeClickListener;
    private VisualizationEventListener citationMouseReleasedListener;
    private VisualizationEventListener citationMouseMoveListener;
    private Node citationLockedNode;
    private boolean citationLockedLayoutWasRunning;
    private float citationLockedOriginalEdgeScale = 1.0f;
    private boolean citationLockedOriginalHideNonSelectedEdges;
    private final Map<String, Boolean> citationLockedOriginalLabelVisibility = new HashMap<>();
    private Node citationLockedHoverNode;
    private float citationLockedHoverOriginalTextSize = 1.0f;
    private boolean citationLockedHoverOriginalVisible;
    private volatile long citationLockedHoverSampleNanos;
    private volatile boolean suppressNextCitationMouseRelease;

    @Override
    public void restored() {
        Properties bridgeConfig = loadBridgeConfig();
        String path = firstNonBlank(
                System.getProperty("borrowedSurface.bridge.path"),
                System.getenv("BORROWED_SURFACE_GEPHI_BRIDGE_PATH"),
                bridgeConfig.getProperty("events"),
                System.getProperty("user.home")
                        + "/.borrowed-surface/gephi/gephi-bridge-events.jsonl");
        writer = new BridgeWriter(Path.of(path));
        String commands = firstNonBlank(
                System.getProperty("borrowedSurface.bridge.command.path"),
                System.getenv("BORROWED_SURFACE_GEPHI_COMMAND_PATH"),
                bridgeConfig.getProperty("commands"),
                Path.of(path).resolveSibling("bridge-commands.jsonl").toString());
        commandPath = Path.of(commands);
        writer.event("bridge_started", Map.of(
                "path", path,
                "command_path", commandPath.toString(),
                "bridge_version", "0.37",
                "gephi_version", System.getProperty("netbeans.buildnumber", "unknown"),
                "capabilities", List.of(
                        "graph.topology",
                        "graph.labels",
                        "layout.lifecycle",
                        "layout.configuration",
                        "layout.schema",
                        "layout.replay",
                        "layout.cancellable_execution",
                        "layout.positions",
                        "appearance",
                        "appearance.functions",
                        "appearance.replay",
                        "appearance.live_edit",
                        "appearance.undo",
                        "filter.replay",
                        "visualization.configuration",
                        "visualization.replay",
                        "visualization.preset_replay",
                        "statistics.execute",
                        "command.readback",
                        "command.capture_snapshot",
                        "lifecycle.heartbeat",
                        "selection.nodes",
                        "selection.command",
                        "selection.mode",
                        "selection.subgraph",
                        "selection.focus_context",
                        "selection.metrics_status",
                        "selection.citation_hover_details",
                        "selection.citation_focus_lock",
                        "legend.semantic_encoding",
                        "filter.query",
                        "filter.visible_graph",
                        "workspace.snapshot"
                )
        ));

        ProjectController projectController = Lookup.getDefault().lookup(ProjectController.class);
        if (projectController != null) {
            projectController.addWorkspaceListener(new WorkspaceListener() {
                @Override
                public void initialize(Workspace workspace) {
                }

                @Override
                public void select(Workspace workspace) {
                    attachWorkspace(workspace);
                }

                @Override
                public void unselect(Workspace workspace) {
                    detachWorkspace();
                }

                @Override
                public void close(Workspace workspace) {
                    String name = workspaceName(workspace);
                    detachWorkspace();
                    writer.event("workspace_closed", Map.of("workspace", name));
                }

                @Override
                public void disable() {
                    detachWorkspace();
                }
            });
            if (projectController.getCurrentWorkspace() != null) {
                attachWorkspace(projectController.getCurrentWorkspace());
            }
        } else {
            writer.event("bridge_warning", Map.of("message", "ProjectController unavailable"));
        }
        registerCitationFocusListeners();

        executor = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread thread = new Thread(r, "borrowed-surface-gephi-bridge");
            thread.setDaemon(true);
            return thread;
        });
        executor.scheduleAtFixedRate(() -> {
            sampleActiveGraphSafely();
            processCommandsSafely();
            if (writer != null) {
                writer.heartbeat(workspaceName(activeWorkspace));
            }
        }, 1, 1, TimeUnit.SECONDS);
        interactionExecutor = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread thread = new Thread(r, "borrowed-surface-gephi-hover");
            thread.setDaemon(true);
            return thread;
        });
        interactionExecutor.scheduleAtFixedRate(
                this::sampleCitationHoverSafely, 150, 150, TimeUnit.MILLISECONDS);
    }

    @Override
    public void close() {
        if (executor != null) {
            executor.shutdownNow();
        }
        if (interactionExecutor != null) {
            interactionExecutor.shutdownNow();
        }
        citationLockedLayoutWasRunning = false;
        unlockCitationFocus("bridge_close", false);
        unregisterCitationFocusListeners();
        clearCitationHoverLabel();
        detachWorkspace();
        if (writer != null) {
            writer.event("bridge_stopped", Map.of());
            writer.close();
        }
    }

    private synchronized void attachWorkspace(Workspace workspace) {
        detachWorkspace();
        activeWorkspace = workspace;
        writer.event("workspace_selected", Map.of("workspace", workspaceName(workspace)));
        attachLayout(workspace);
        initializeGraphObserver(workspace);
        previousNodes.clear();
        previousEdges.clear();
        previousSelection.clear();
        previousFilterState = "";
        semanticLegendEnabled = false;
        semanticLegendShown = false;
        layoutSchemaCache = new ArrayList<>();
        sampleActiveGraphSafely();
    }

    private synchronized void detachWorkspace() {
        citationLockedLayoutWasRunning = false;
        unlockCitationFocus("workspace_detached", false);
        clearCitationHoverLabel();
        if (layoutModel != null && layoutListener != null) {
            layoutModel.removePropertyChangeListener(layoutListener);
        }
        layoutModel = null;
        layoutListener = null;
        if (graphObserver != null && !graphObserver.isDestroyed()) {
            graphObserver.destroy();
        }
        graphObserver = null;
        activeWorkspace = null;
        previousNodes.clear();
        previousEdges.clear();
        previousSelection.clear();
        previousFilterState = "";
        semanticLegendEnabled = false;
        semanticLegendShown = false;
        layoutSchemaCache = new ArrayList<>();
    }

    private void registerCitationFocusListeners() {
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller == null) {
            writer.event("bridge_warning", Map.of(
                    "message", "VisualizationController unavailable for citation focus locking"
            ));
            return;
        }
        citationNodeClickListener = new VisualizationEventListener() {
            @Override
            public boolean handleEvent(VisualizationEvent event) {
                Object data = event.getData();
                if (!(data instanceof Node[] nodes) || nodes.length == 0) {
                    return false;
                }
                Node target = largestCitationNode(nodes);
                if (target != null) {
                    suppressNextCitationMouseRelease = true;
                    if (interactionExecutor != null) {
                        interactionExecutor.schedule(
                                () -> lockCitationFocus(target), 60, TimeUnit.MILLISECONDS
                        );
                    } else {
                        lockCitationFocus(target);
                    }
                    // Preserve Gephi's native click selection. The delayed
                    // citation focus augments the selection after Gephi has
                    // processed the click; consuming this event prevents the
                    // selected node from reaching the bridge read-back.
                    return false;
                }
                return false;
            }

            @Override
            public VisualizationEvent.Type getType() {
                return VisualizationEvent.Type.NODE_LEFT_CLICK;
            }
        };
        citationMouseReleasedListener = new VisualizationEventListener() {
            @Override
            public boolean handleEvent(VisualizationEvent event) {
                if (suppressNextCitationMouseRelease) {
                    suppressNextCitationMouseRelease = false;
                    return false;
                }
                lockCurrentCitationSelection();
                return false;
            }

            @Override
            public VisualizationEvent.Type getType() {
                return VisualizationEvent.Type.MOUSE_RELEASED;
            }
        };
        citationMouseMoveListener = new VisualizationEventListener() {
            @Override
            public boolean handleEvent(VisualizationEvent event) {
                if (!(event.getData() instanceof float[] position) || position.length < 4) {
                    return false;
                }
                if (citationLockedNode == null) {
                    return false;
                }
                long now = System.nanoTime();
                if (now - citationLockedHoverSampleNanos < TimeUnit.MILLISECONDS.toNanos(60)) {
                    return false;
                }
                citationLockedHoverSampleNanos = now;
                float worldX = position[2];
                float worldY = position[3];
                if (interactionExecutor != null) {
                    interactionExecutor.execute(
                            () -> updateCitationLockedHoverLabel(worldX, worldY)
                    );
                }
                return false;
            }

            @Override
            public VisualizationEvent.Type getType() {
                return VisualizationEvent.Type.MOUSE_MOVE;
            }
        };
        controller.addListener(citationNodeClickListener);
        controller.addListener(citationMouseReleasedListener);
        controller.addListener(citationMouseMoveListener);
    }

    private void unregisterCitationFocusListeners() {
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller == null) {
            return;
        }
        if (citationNodeClickListener != null) {
            controller.removeListener(citationNodeClickListener);
        }
        if (citationMouseReleasedListener != null) {
            controller.removeListener(citationMouseReleasedListener);
        }
        if (citationMouseMoveListener != null) {
            controller.removeListener(citationMouseMoveListener);
        }
        citationNodeClickListener = null;
        citationMouseReleasedListener = null;
        citationMouseMoveListener = null;
    }

    private void attachLayout(Workspace workspace) {
        LayoutController layoutController = Lookup.getDefault().lookup(LayoutController.class);
        if (layoutController == null) {
            writer.event("bridge_warning", Map.of("message", "LayoutController unavailable"));
            return;
        }
        layoutModel = layoutController.getModel(workspace);
        if (layoutModel == null) {
            return;
        }
        Layout selected = layoutModel.getSelectedLayout();
        selectedLayout = layoutName(selected);
        layoutListener = this::recordLayoutChange;
        layoutModel.addPropertyChangeListener(layoutListener);
    }

    private void recordLayoutChange(PropertyChangeEvent event) {
        String property = String.valueOf(event.getPropertyName());
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("property", property);
        payload.put("workspace", workspaceName(activeWorkspace));
        payload.put("capture_level", "app_event");
        if (LayoutModel.SELECTED_LAYOUT.equals(property)) {
            selectedLayout = layoutName(layoutModel != null ? layoutModel.getSelectedLayout() : null);
            payload.put("layout", selectedLayout);
            payload.put("layout_properties", currentLayoutConfiguration());
            writer.event("layout_selected", payload);
        } else if (LayoutModel.RUNNING.equals(property)) {
            boolean running = Boolean.TRUE.equals(event.getNewValue());
            payload.put("layout", selectedLayout);
            payload.put("running", running);
            payload.put("layout_properties", currentLayoutConfiguration());
            writer.event(running ? "layout_run" : "layout_stopped", payload);
        } else {
            payload.put("layout", selectedLayout);
            payload.put("old", String.valueOf(event.getOldValue()));
            payload.put("new", String.valueOf(event.getNewValue()));
            payload.put("layout_properties", currentLayoutConfiguration());
            writer.event("layout_changed", payload);
        }
    }

    private void processCommandsSafely() {
        try {
            processCommands();
        } catch (Throwable error) {
            if (writer != null) {
                writer.event("bridge_error", Map.of("message", "Command processing failed: " + error));
            }
        }
    }

    private synchronized void processCommands() throws IOException {
        if (writer == null || activeWorkspace == null || commandPath == null || !Files.exists(commandPath)) {
            return;
        }
        for (String line : Files.readAllLines(commandPath, StandardCharsets.UTF_8)) {
            if (line == null || line.isBlank()) {
                continue;
            }
            JsonObject command;
            try {
                command = gson.fromJson(line, JsonObject.class);
            } catch (Throwable error) {
                writer.event("command_failed", Map.of(
                        "command_id", "",
                        "command_type", "invalid_json",
                        "message", error.toString()
                ));
                continue;
            }
            String commandId = stringValue(command, "command_id", "");
            String commandType = stringValue(command, "type", "");
            if (commandId.isBlank() || processedCommandIds.contains(commandId)) {
                continue;
            }
            JsonObject payload = command.has("payload") && command.get("payload").isJsonObject()
                    ? command.getAsJsonObject("payload")
                    : new JsonObject();
            GraphModel graphModel = currentGraphModel();
            Graph graph = graphModel == null ? null : graphModel.getGraph();
            if (graph == null || graph.getNodeCount() == 0) {
                continue;
            }
            try {
                Map<String, Object> result = switch (commandType) {
                    case "apply_configuration" -> applyConfiguration(payload);
                    case "apply_visualization_preset" -> applyVisualizationPreset(payload, graph);
                    case "apply_colors" -> applyColorCommand(payload, graph);
                    case "undo_colors" -> undoColorCommand(graph);
                    case "run_layout" -> runLayoutCommand(payload);
                    case "run_statistics" -> runStatisticsCommand(payload);
                    case "select_nodes" -> selectNodesCommand(payload, graphModel, graph);
                    case "capture_snapshot" -> captureSnapshotCommand(payload, graph);
                    default -> throw new IllegalArgumentException("Unsupported command type: " + commandType);
                };
                processedCommandIds.add(commandId);
                Map<String, Object> event = new LinkedHashMap<>();
                event.put("command_id", commandId);
                event.put("command_type", commandType);
                event.put("procedure_step_id", stringValue(command, "procedure_step_id", ""));
                event.put("result", result);
                writer.event("command_completed", event);
                writeWorkspaceSnapshotSafely();
            } catch (Throwable error) {
                processedCommandIds.add(commandId);
                writer.event("command_failed", Map.of(
                        "command_id", commandId,
                        "command_type", commandType,
                        "procedure_step_id", stringValue(command, "procedure_step_id", ""),
                        "message", error.toString()
                ));
            }
        }
    }

    private static String firstNonBlank(String... values) {
        for (String value : values) {
            if (value != null && !value.isBlank()) {
                return value;
            }
        }
        return "";
    }

    private static Path bridgeConfigPath() {
        String configured = firstNonBlank(
                System.getProperty("borrowedSurface.bridge.config"),
                System.getenv("BORROWED_SURFACE_GEPHI_CONFIG"));
        if (!configured.isBlank()) {
            return Path.of(configured);
        }
        String osName = System.getProperty("os.name", "").toLowerCase();
        if (osName.contains("mac")) {
            return Path.of(
                    System.getProperty("user.home"),
                    "Library",
                    "Application Support",
                    "BorrowedSurface",
                    "gephi-bridge.properties");
        }
        if (osName.contains("win")) {
            String appData = firstNonBlank(System.getenv("APPDATA"));
            Path root = appData.isBlank()
                    ? Path.of(System.getProperty("user.home"), "AppData", "Roaming")
                    : Path.of(appData);
            return root.resolve("BorrowedSurface").resolve("gephi-bridge.properties");
        }
        String xdgConfig = firstNonBlank(System.getenv("XDG_CONFIG_HOME"));
        Path root = xdgConfig.isBlank()
                ? Path.of(System.getProperty("user.home"), ".config")
                : Path.of(xdgConfig);
        return root.resolve("BorrowedSurface").resolve("gephi-bridge.properties");
    }

    private static Properties loadBridgeConfig() {
        Properties properties = new Properties();
        Path config = bridgeConfigPath();
        if (!Files.isRegularFile(config)) {
            return properties;
        }
        try (var reader = Files.newBufferedReader(config, StandardCharsets.UTF_8)) {
            properties.load(reader);
        } catch (IOException error) {
            // The explicit JVM/environment paths and home fallback remain usable.
        }
        return properties;
    }

    private Map<String, Object> captureSnapshotCommand(JsonObject payload, Graph graph) {
        sampleActiveGraphSafely();
        writeWorkspaceSnapshotSafely();
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("checkpoint_id", stringValue(payload, "checkpoint_id", ""));
        result.put("workspace", workspaceName(activeWorkspace));
        result.put("node_count", graph.getNodeCount());
        result.put("edge_count", graph.getEdgeCount());
        result.put("selected_node_ids", currentSelectedNodeIds());
        result.put("captured", true);
        return result;
    }

    private Map<String, Object> applyColorCommand(JsonObject payload, Graph graph) {
        Map<String, Integer> nodeColors = new HashMap<>();
        Map<String, Integer> edgeColors = new HashMap<>();
        for (Node node : graph.getNodes()) {
            nodeColors.put(String.valueOf(node.getId()), rgba(node.getColor()));
        }
        for (Edge edge : graph.getEdges()) {
            edgeColors.put(String.valueOf(edge.getId()), rgba(edge.getColor()));
        }
        int changedNodes = payload.has("node") && payload.get("node").isJsonObject()
                ? applyElementColors(graph, payload.getAsJsonObject("node"), true)
                : 0;
        int changedEdges = payload.has("edge") && payload.get("edge").isJsonObject()
                ? applyElementColors(graph, payload.getAsJsonObject("edge"), false)
                : 0;
        VisualizationController visualization = Lookup.getDefault().lookup(VisualizationController.class);
        if (changedEdges > 0 && visualization != null) {
            VisualizationModel model = activeWorkspace == null
                    ? null : visualization.getModel(activeWorkspace);
            previousCommandEdgeColorMode = model == null ? null : model.getEdgeColorMode();
            visualization.setEdgeColorMode(EdgeColorMode.SELF);
        }
        if (changedNodes > 0 || changedEdges > 0) {
            previousCommandNodeColors = nodeColors;
            previousCommandEdgeColors = edgeColors;
            commandColorUndoAvailable = true;
        }
        return Map.of(
                "changed_nodes", changedNodes,
                "changed_edges", changedEdges,
                "undo_available", commandColorUndoAvailable
        );
    }

    private Map<String, Object> applyVisualizationPreset(
            JsonObject payload,
            Graph graph
    ) throws Exception {
        List<String> applied = new ArrayList<>();
        List<String> warnings = new ArrayList<>();
        JsonObject nodeStates = payload.has("nodes") && payload.get("nodes").isJsonObject()
                ? payload.getAsJsonObject("nodes") : new JsonObject();
        JsonObject edgeStates = payload.has("edges") && payload.get("edges").isJsonObject()
                ? payload.getAsJsonObject("edges") : new JsonObject();
        int changedNodes = 0;
        int changedEdges = 0;
        for (Node node : graph.getNodes()) {
            JsonElement element = nodeStates.get(String.valueOf(node.getId()));
            if (element == null || !element.isJsonObject()) {
                continue;
            }
            JsonObject state = element.getAsJsonObject();
            if (state.has("x")) {
                node.setX(state.get("x").getAsFloat());
            }
            if (state.has("y")) {
                node.setY(state.get("y").getAsFloat());
            }
            if (state.has("z")) {
                node.setZ(state.get("z").getAsFloat());
            }
            if (state.has("size")) {
                node.setSize(Math.max(0.1f, state.get("size").getAsFloat()));
            }
            if (state.has("color_rgba")) {
                node.setColor(new Color(state.get("color_rgba").getAsInt(), true));
            }
            changedNodes++;
        }
        for (Edge edge : graph.getEdges()) {
            JsonElement element = edgeStates.get(String.valueOf(edge.getId()));
            if (element == null || !element.isJsonObject()) {
                continue;
            }
            JsonObject state = element.getAsJsonObject();
            if (state.has("color_rgba")) {
                edge.setColor(new Color(state.get("color_rgba").getAsInt(), true));
                changedEdges++;
            }
        }
        applied.add("visualization_preset:nodes=" + changedNodes);
        applied.add("visualization_preset:edges=" + changedEdges);
        if (payload.has("layout") && payload.get("layout").isJsonObject()) {
            applyLayoutConfiguration(payload.getAsJsonObject("layout"), applied, warnings);
        }
        if (payload.has("visualization") && payload.get("visualization").isJsonObject()) {
            applyVisualizationConfiguration(
                    payload.getAsJsonObject("visualization"),
                    applied,
                    warnings
            );
        }
        return Map.of(
                "changed_nodes", changedNodes,
                "changed_edges", changedEdges,
                "applied", applied,
                "warnings", warnings
        );
    }

    private int applyElementColors(Graph graph, JsonObject descriptor, boolean nodes) {
        String mode = stringValue(descriptor, "mode", "uniform");
        String attribute = stringValue(descriptor, "attribute", "");
        JsonObject categoryColors = descriptor.has("category_colors")
                && descriptor.get("category_colors").isJsonObject()
                ? descriptor.getAsJsonObject("category_colors") : new JsonObject();
        int defaultColor = descriptor.has("default_rgba")
                ? descriptor.get("default_rgba").getAsInt() : 0;
        int minimumColor = descriptor.has("min_rgba")
                ? descriptor.get("min_rgba").getAsInt() : defaultColor;
        int maximumColor = descriptor.has("max_rgba")
                ? descriptor.get("max_rgba").getAsInt() : defaultColor;
        double minimum = descriptor.has("minimum")
                ? descriptor.get("minimum").getAsDouble() : 0.0;
        double maximum = descriptor.has("maximum")
                ? descriptor.get("maximum").getAsDouble() : minimum;
        int changed = 0;
        Iterable<? extends org.gephi.graph.api.Element> elements = nodes
                ? graph.getNodes() : graph.getEdges();
        for (org.gephi.graph.api.Element element : elements) {
            Integer selectedColor = null;
            if ("partition".equals(mode)) {
                Object value = attributeValue(element, attribute);
                JsonElement color = value == null ? null : categoryColors.get(String.valueOf(value));
                if (color != null) {
                    selectedColor = color.getAsInt();
                } else if (descriptor.has("default_rgba")) {
                    selectedColor = defaultColor;
                }
            } else if ("ranking".equals(mode)) {
                Object value = attributeValue(element, attribute);
                if (value instanceof Number number) {
                    double ratio = maximum <= minimum ? 0.5
                            : Math.max(0.0, Math.min(1.0, (number.doubleValue() - minimum) / (maximum - minimum)));
                    selectedColor = interpolateRgba(minimumColor, maximumColor, ratio);
                }
            } else if (descriptor.has("default_rgba")) {
                selectedColor = defaultColor;
            }
            if (selectedColor == null) {
                continue;
            }
            Color color = new Color(selectedColor, true);
            if (element instanceof Node node) {
                node.setColor(color);
            } else if (element instanceof Edge edge) {
                edge.setColor(color);
            }
            changed++;
        }
        return changed;
    }

    private int interpolateRgba(int leftRgba, int rightRgba, double ratio) {
        Color left = new Color(leftRgba, true);
        Color right = new Color(rightRgba, true);
        int red = (int) Math.round(left.getRed() + (right.getRed() - left.getRed()) * ratio);
        int green = (int) Math.round(left.getGreen() + (right.getGreen() - left.getGreen()) * ratio);
        int blue = (int) Math.round(left.getBlue() + (right.getBlue() - left.getBlue()) * ratio);
        int alpha = (int) Math.round(left.getAlpha() + (right.getAlpha() - left.getAlpha()) * ratio);
        return new Color(red, green, blue, alpha).getRGB();
    }

    private Map<String, Object> undoColorCommand(Graph graph) {
        if (!commandColorUndoAvailable) {
            return Map.of("restored_nodes", 0, "restored_edges", 0, "undo_available", false);
        }
        int restoredNodes = 0;
        int restoredEdges = 0;
        for (Node node : graph.getNodes()) {
            Integer color = previousCommandNodeColors.get(String.valueOf(node.getId()));
            if (color != null) {
                node.setColor(new Color(color, true));
                restoredNodes++;
            }
        }
        for (Edge edge : graph.getEdges()) {
            Integer color = previousCommandEdgeColors.get(String.valueOf(edge.getId()));
            if (color != null) {
                edge.setColor(new Color(color, true));
                restoredEdges++;
            }
        }
        VisualizationController visualization = Lookup.getDefault().lookup(VisualizationController.class);
        if (visualization != null && previousCommandEdgeColorMode != null) {
            visualization.setEdgeColorMode(previousCommandEdgeColorMode);
        }
        commandColorUndoAvailable = false;
        previousCommandNodeColors = new HashMap<>();
        previousCommandEdgeColors = new HashMap<>();
        previousCommandEdgeColorMode = null;
        return Map.of(
                "restored_nodes", restoredNodes,
                "restored_edges", restoredEdges,
                "undo_available", false
        );
    }

    private GraphModel currentGraphModel() {
        GraphController controller = Lookup.getDefault().lookup(GraphController.class);
        return controller == null || activeWorkspace == null
                ? null
                : controller.getGraphModel(activeWorkspace);
    }

    private Map<String, Object> applyConfiguration(JsonObject payload) throws Exception {
        List<String> applied = new ArrayList<>();
        List<String> warnings = new ArrayList<>();
        if (payload.has("layout") && payload.get("layout").isJsonObject()) {
            applyLayoutConfiguration(payload.getAsJsonObject("layout"), applied, warnings);
        }
        if (payload.has("visualization") && payload.get("visualization").isJsonObject()) {
            applyVisualizationConfiguration(payload.getAsJsonObject("visualization"), applied, warnings);
        }
        if (payload.has("appearance") && payload.get("appearance").isJsonObject()) {
            applyAppearanceConfiguration(payload.getAsJsonObject("appearance"), applied, warnings);
        }
        if (payload.has("filter") && payload.get("filter").isJsonObject()) {
            applyFilterConfiguration(payload.getAsJsonObject("filter"), applied, warnings);
        }
        if (booleanValue(payload, "execute_layout", false)) {
            LayoutController controller = Lookup.getDefault().lookup(LayoutController.class);
            if (controller != null && controller.canExecute()) {
                executeConfiguredLayout(controller, payload, applied, warnings);
            } else {
                warnings.add("Layout could not be executed.");
            }
        }
        return Map.of("applied", applied, "warnings", warnings);
    }

    private void executeConfiguredLayout(
            LayoutController controller,
            JsonObject payload,
            List<String> applied,
            List<String> warnings
    ) throws InterruptedException {
        int iterations = payload.has("iterations")
                ? Math.max(1, payload.get("iterations").getAsInt()) : 0;
        Map<Node, Boolean> seedAnchorFixedStates = new LinkedHashMap<>();
        boolean preserveSeedAnchors = booleanValue(payload, "preserve_seed_anchors", false);
        Path cancellationPath = null;
        String cancellationPathValue = stringValue(payload, "cancel_path", "");
        if (!cancellationPathValue.isBlank()) {
            try {
                cancellationPath = Path.of(cancellationPathValue);
            } catch (Throwable ignored) {
                warnings.add("Layout cancellation signal path was invalid.");
            }
        }
        if (preserveSeedAnchors && iterations > 0) {
            GraphModel graphModel = currentGraphModel();
            Graph graph = graphModel == null ? null : graphModel.getGraph();
            if (graph != null) {
                for (Node node : graph.getNodes()) {
                    if (truthy(attributeValue(node, "layout_anchor", "forceatlas_seed_anchor"))) {
                        seedAnchorFixedStates.put(node, node.isFixed());
                        node.setFixed(true);
                    }
                }
                applied.add("layout_seed_anchors_fixed:" + seedAnchorFixedStates.size());
            }
        } else if (preserveSeedAnchors) {
            warnings.add("Seed anchors require a bounded layout iteration count.");
        }
        if (iterations <= 0) {
            controller.executeLayout();
            applied.add("layout_execution_started");
            return;
        }
        try {
            controller.executeLayout(iterations);
            int timeoutSeconds = payload.has("layout_timeout_seconds")
                    ? Math.max(1, payload.get("layout_timeout_seconds").getAsInt())
                    : 90;
            long deadline = System.currentTimeMillis() + timeoutSeconds * 1000L;
            boolean cancelled = false;
            while (controller.canStop() && System.currentTimeMillis() < deadline) {
                if (cancellationPath != null && Files.exists(cancellationPath)) {
                    controller.stopLayout();
                    cancelled = true;
                    applied.add("layout_cancelled_by_user");
                    warnings.add("Layout was cancelled; the latest graph state was retained.");
                    break;
                }
                Thread.sleep(100L);
            }
            if (!cancelled && controller.canStop()) {
                controller.stopLayout();
                warnings.add(
                        "Layout reached the " + timeoutSeconds
                                + " second execution limit and was stopped."
                );
                applied.add("layout_stopped_at_time_limit");
            } else if (!cancelled) {
                applied.add("layout_iterations_completed:" + iterations);
            }
        } finally {
            if (cancellationPath != null) {
                try {
                    Files.deleteIfExists(cancellationPath);
                } catch (IOException ignored) {
                }
            }
            for (Map.Entry<Node, Boolean> entry : seedAnchorFixedStates.entrySet()) {
                entry.getKey().setFixed(entry.getValue());
            }
            if (!seedAnchorFixedStates.isEmpty()) {
                applied.add("layout_seed_anchors_restored:" + seedAnchorFixedStates.size());
            }
        }
        VisualizationController visualizationController = Lookup.getDefault().lookup(
                VisualizationController.class
        );
        if (visualizationController != null) {
            visualizationController.centerOnGraph();
            applied.add("visualization:center_after_layout");
            if (executor != null) {
                executor.schedule(() -> {
                    try {
                        visualizationController.centerOnGraph();
                        VisualizationModel visualizationModel = visualizationController.getModel(activeWorkspace);
                        float fittedZoom = visualizationModel == null ? 0.0f : visualizationModel.getZoom();
                        float displayZoom = fittedZoom;
                        if (Float.isFinite(fittedZoom) && fittedZoom > 0.0f) {
                            displayZoom = fittedZoom * 0.88f;
                            visualizationController.setZoom(displayZoom);
                        }
                        if (writer != null) {
                            Map<String, Object> centerEvent = new LinkedHashMap<>();
                            centerEvent.put("capture_level", "app_event");
                            centerEvent.put("workspace", workspaceName(activeWorkspace));
                            centerEvent.put("reason", "post_layout_render_sync");
                            centerEvent.put("fitted_zoom", fittedZoom);
                            centerEvent.put("display_zoom", displayZoom);
                            writer.event("visualization_centered", centerEvent);
                        }
                    } catch (Throwable error) {
                        if (writer != null) {
                            writer.event("bridge_error", Map.of(
                                    "message", "Delayed post-layout centering failed: " + error
                            ));
                        }
                    }
                }, 1200, TimeUnit.MILLISECONDS);
                applied.add("visualization:center_after_layout_delayed");
                executor.schedule(() -> {
                    try {
                        visualizationController.centerOnGraph();
                        if (writer != null) {
                            writer.event("visualization_centered", Map.of(
                                    "capture_level", "app_event",
                                    "workspace", workspaceName(activeWorkspace),
                                    "reason", "post_layout_final_fit"
                            ));
                        }
                    } catch (Throwable error) {
                        if (writer != null) {
                            writer.event("bridge_error", Map.of(
                                    "message", "Final post-layout fitting failed: " + error
                            ));
                        }
                    }
                }, 4000, TimeUnit.MILLISECONDS);
                applied.add("visualization:center_after_layout_final_fit");
            }
        }
    }

    private void applyLayoutConfiguration(
            JsonObject descriptor,
            List<String> applied,
            List<String> warnings
    ) throws Exception {
        String algorithm = stringValue(descriptor, "algorithm", "");
        if (algorithm.isBlank()) {
            warnings.add("No layout algorithm was captured.");
            return;
        }
        LayoutController controller = Lookup.getDefault().lookup(LayoutController.class);
        LayoutModel model = controller == null || activeWorkspace == null
                ? null : controller.getModel(activeWorkspace);
        if (controller == null || model == null) {
            warnings.add("Layout controller is unavailable.");
            return;
        }
        LayoutBuilder matchedBuilder = null;
        for (LayoutBuilder builder : Lookup.getDefault().lookupAll(LayoutBuilder.class)) {
            if (normalizeName(builder.getName()).equals(normalizeName(algorithm))) {
                matchedBuilder = builder;
                break;
            }
        }
        if (matchedBuilder == null) {
            warnings.add("Layout algorithm is unavailable: " + algorithm);
            return;
        }
        Layout layout = model.getLayout(matchedBuilder);
        if (layout == null) {
            layout = matchedBuilder.buildLayout();
            GraphModel graphModel = currentGraphModel();
            if (graphModel != null) {
                layout.setGraphModel(graphModel);
            }
        }
        controller.setLayout(layout);
        JsonObject properties = descriptor.has("properties") && descriptor.get("properties").isJsonObject()
                ? descriptor.getAsJsonObject("properties")
                : new JsonObject();
        for (LayoutProperty layoutProperty : layout.getProperties()) {
            String canonicalName = layoutProperty.getCanonicalName();
            String propertyName = layoutProperty.getProperty().getName();
            JsonElement value = properties.get(canonicalName);
            if (value == null) {
                value = properties.get(propertyName);
            }
            if (value == null || !layoutProperty.getProperty().canWrite()) {
                continue;
            }
            Object converted = convertJsonValue(
                    value,
                    layoutProperty.getProperty().getValueType(),
                    layoutProperty.getProperty().getPropertyEditor()
            );
            layoutProperty.getProperty().setValue(converted);
            applied.add("layout_property:" + (canonicalName == null ? propertyName : canonicalName));
        }
        selectedLayout = layoutName(layout);
        applied.add("layout:" + selectedLayout);
    }

    private void applyVisualizationConfiguration(
            JsonObject descriptor,
            List<String> applied,
            List<String> warnings
    ) {
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller == null) {
            warnings.add("Visualization controller is unavailable.");
            return;
        }
        if (descriptor.has("background_rgba")) {
            controller.setBackgroundColor(new Color(descriptor.get("background_rgba").getAsInt(), true));
            applied.add("visualization:background");
        }
        if (descriptor.has("node_scale")) {
            controller.setNodeScale(descriptor.get("node_scale").getAsFloat());
            applied.add("visualization:node_scale");
        }
        if (descriptor.has("show_edges")) {
            controller.setShowEdges(descriptor.get("show_edges").getAsBoolean());
            applied.add("visualization:show_edges");
        }
        if (descriptor.has("edge_color_mode")) {
            controller.setEdgeColorMode(EdgeColorMode.valueOf(descriptor.get("edge_color_mode").getAsString()));
            applied.add("visualization:edge_color_mode");
        }
        if (descriptor.has("edge_scale")) {
            controller.setEdgeScale(descriptor.get("edge_scale").getAsFloat());
            applied.add("visualization:edge_scale");
        }
        if (descriptor.has("use_edge_weight")) {
            controller.setUseEdgeWeight(descriptor.get("use_edge_weight").getAsBoolean());
        }
        if (descriptor.has("rescale_edge_weight")) {
            controller.setRescaleEdgeWeight(descriptor.get("rescale_edge_weight").getAsBoolean());
        }
        if (descriptor.has("show_node_labels")) {
            controller.setShowNodeLabels(descriptor.get("show_node_labels").getAsBoolean());
        }
        if (descriptor.has("node_label_color_mode")) {
            controller.setNodeLabelColorMode(
                    LabelColorMode.valueOf(descriptor.get("node_label_color_mode").getAsString())
            );
        }
        if (descriptor.has("node_label_rgba")) {
            GraphModel graphModel = currentGraphModel();
            if (graphModel == null) {
                warnings.add("Node label color requires a loaded graph.");
            } else {
                Color labelColor = new Color(descriptor.get("node_label_rgba").getAsInt(), true);
                for (Node node : graphModel.getGraph().getNodes()) {
                    node.getTextProperties().setColor(labelColor);
                }
                applied.add("visualization:node_label_rgba");
            }
        }
        if (descriptor.has("node_label_size_mode")) {
            controller.setNodeLabelSizeMode(
                    LabelSizeMode.valueOf(descriptor.get("node_label_size_mode").getAsString())
            );
        }
        if (descriptor.has("node_label_scale")) {
            controller.setNodeLabelScale(descriptor.get("node_label_scale").getAsFloat());
        }
        VisualizationModel model = activeWorkspace == null
                ? null : controller.getModel(activeWorkspace);
        if (descriptor.has("node_label_font_size")
                || descriptor.has("node_label_font_bold")) {
            Font currentFont = model == null ? null : model.getNodeLabelFont();
            if (currentFont == null) {
                currentFont = new Font(Font.SANS_SERIF, Font.PLAIN, 12);
            }
            float fontSize = descriptor.has("node_label_font_size")
                    ? descriptor.get("node_label_font_size").getAsFloat()
                    : currentFont.getSize2D();
            int fontStyle = descriptor.has("node_label_font_bold")
                    ? (descriptor.get("node_label_font_bold").getAsBoolean() ? Font.BOLD : Font.PLAIN)
                    : currentFont.getStyle();
            controller.setNodeLabelFont(currentFont.deriveFont(fontStyle, fontSize));
            applied.add("visualization:node_label_font");
        }
        if (descriptor.has("node_label_fit_to_node_size")) {
            controller.setNodeLabelFitToNodeSize(
                    descriptor.get("node_label_fit_to_node_size").getAsBoolean()
            );
            applied.add("visualization:node_label_fit_to_node_size");
        }
        if (descriptor.has("show_edge_labels")) {
            controller.setShowEdgeLabels(descriptor.get("show_edge_labels").getAsBoolean());
        }
        if (descriptor.has("auto_select_neighbors")) {
            controller.setAutoSelectNeighbors(descriptor.get("auto_select_neighbors").getAsBoolean());
            applied.add("visualization:auto_select_neighbors");
        }
        if (descriptor.has("cross_partition_focus")) {
            crossPartitionFocusEnabled = descriptor.get("cross_partition_focus").getAsBoolean();
            applied.add("visualization:cross_partition_focus");
        }
        if (descriptor.has("lighten_non_selected_auto")) {
            controller.setLightenNonSelectedAuto(descriptor.get("lighten_non_selected_auto").getAsBoolean());
            applied.add("visualization:lighten_non_selected_auto");
        }
        if (descriptor.has("hide_non_selected_edges")) {
            controller.setHideNonSelectedEdges(descriptor.get("hide_non_selected_edges").getAsBoolean());
            applied.add("visualization:hide_non_selected_edges");
        }
        if (descriptor.has("edge_selection_color")) {
            controller.setEdgeSelectionColor(descriptor.get("edge_selection_color").getAsBoolean());
            applied.add("visualization:edge_selection_color");
        }
        if (descriptor.has("edge_in_selection_rgba")) {
            controller.setEdgeInSelectionColor(
                    new Color(descriptor.get("edge_in_selection_rgba").getAsInt(), true)
            );
            applied.add("visualization:edge_in_selection_color");
        }
        if (descriptor.has("edge_out_selection_rgba")) {
            controller.setEdgeOutSelectionColor(
                    new Color(descriptor.get("edge_out_selection_rgba").getAsInt(), true)
            );
            applied.add("visualization:edge_out_selection_color");
        }
        if (descriptor.has("edge_both_selection_rgba")) {
            controller.setEdgeBothSelectionColor(
                    new Color(descriptor.get("edge_both_selection_rgba").getAsInt(), true)
            );
            applied.add("visualization:edge_both_selection_color");
        }
        if (descriptor.has("hide_non_selected_node_labels")) {
            controller.setHideNonSelectedNodeLabels(
                    descriptor.get("hide_non_selected_node_labels").getAsBoolean()
            );
            applied.add("visualization:hide_non_selected_node_labels");
        }
        if (descriptor.has("priority_node_labels")) {
            priorityNodeLabelsEnabled = descriptor.get("priority_node_labels").getAsBoolean();
            applyFocusNodeLabels(List.of());
            applied.add("visualization:priority_node_labels");
        }
        if (descriptor.has("avoid_node_label_overlap")) {
            controller.setAvoidNodeLabelOverlap(
                    descriptor.get("avoid_node_label_overlap").getAsBoolean()
            );
            applied.add("visualization:avoid_node_label_overlap");
        }
        if (descriptor.has("semantic_legend_enabled")) {
            semanticLegendEnabled = descriptor.get("semantic_legend_enabled").getAsBoolean();
            if (!semanticLegendEnabled) {
                SemanticLegendTopComponent.hideLegend();
                semanticLegendShown = false;
            }
            applied.add("visualization:semantic_legend_enabled");
        }
        if (descriptor.has("center_on_graph")
                && descriptor.get("center_on_graph").getAsBoolean()) {
            controller.centerOnGraph();
            applied.add("visualization:center_on_graph");
        }
        if (descriptor.has("edge_label_color_mode")) {
            controller.setEdgeLabelColorMode(
                    LabelColorMode.valueOf(descriptor.get("edge_label_color_mode").getAsString())
            );
        }
        if (descriptor.has("edge_label_size_mode")) {
            controller.setEdgeLabelSizeMode(
                    LabelSizeMode.valueOf(descriptor.get("edge_label_size_mode").getAsString())
            );
        }
        if (descriptor.has("edge_label_scale")) {
            controller.setEdgeLabelScale(descriptor.get("edge_label_scale").getAsFloat());
        }
        applied.add("visualization:rendering_configuration");
    }

    private void applyAppearanceConfiguration(
            JsonObject descriptor,
            List<String> applied,
            List<String> warnings
    ) throws Exception {
        AppearanceController controller = Lookup.getDefault().lookup(AppearanceController.class);
        AppearanceModel model = controller == null || activeWorkspace == null
                ? null : controller.getModel(activeWorkspace);
        if (controller == null || model == null) {
            warnings.add("Appearance controller is unavailable.");
            return;
        }
        if (descriptor.has("ranking_local_scale")) {
            controller.setUseRankingLocalScale(descriptor.get("ranking_local_scale").getAsBoolean());
        }
        if (descriptor.has("partition_local_scale")) {
            controller.setUsePartitionLocalScale(descriptor.get("partition_local_scale").getAsBoolean());
        }
        if (descriptor.has("transform_null_values")) {
            controller.setTransformNullValues(descriptor.get("transform_null_values").getAsBoolean());
        }
        int appliedFunctions = 0;
        for (String key : List.of("node_functions", "edge_functions")) {
            if (!descriptor.has(key) || !descriptor.get(key).isJsonArray()) {
                continue;
            }
            for (JsonElement element : descriptor.getAsJsonArray(key)) {
                if (!element.isJsonObject()) {
                    continue;
                }
                JsonObject functionDescriptor = element.getAsJsonObject();
                if (functionDescriptor.has("applied")
                        && !functionDescriptor.get("applied").getAsBoolean()) {
                    continue;
                }
                Function function = findAppearanceFunction(model, functionDescriptor, key.startsWith("node"));
                if (function == null) {
                    warnings.add(
                            "Appearance function unavailable for attribute "
                            + stringValue(functionDescriptor, "attribute_id", "")
                    );
                    continue;
                }
                applyTransformerProperties(function.getTransformer(), functionDescriptor);
                applyPartitionColors(function, functionDescriptor);
                controller.transform(function);
                appliedFunctions++;
            }
        }
        if (appliedFunctions > 0) {
            applied.add("appearance:functions=" + appliedFunctions);
        } else {
            warnings.add("No confidently applied appearance function was available for replay.");
        }
    }

    private Function findAppearanceFunction(
            AppearanceModel model,
            JsonObject descriptor,
            boolean node
    ) {
        String attributeId = stringValue(descriptor, "attribute_id", "");
        String transformerClass = stringValue(descriptor, "transformer_class", "");
        Function[] functions = node ? model.getNodeFunctions() : model.getEdgeFunctions();
        for (Function function : functions) {
            if (!(function instanceof AttributeFunction attributeFunction)) {
                continue;
            }
            Column column = attributeFunction.getColumn();
            String candidateId = column == null ? "" : column.getId();
            String candidateTitle = column == null ? "" : column.getTitle();
            String candidateTransformer = function.getTransformer() == null
                    ? "" : function.getTransformer().getClass().getName();
            if (
                    (attributeId.equals(candidateId) || attributeId.equals(candidateTitle))
                    && (
                            transformerClass.isBlank()
                            || candidateTransformer.equals(transformerClass)
                            || candidateTransformer.endsWith(simpleClassName(transformerClass))
                    )
            ) {
                return function;
            }
        }
        return null;
    }

    private void applyTransformerProperties(
            Object transformer,
            JsonObject descriptor
    ) throws Exception {
        if (transformer == null
                || !descriptor.has("transformer_properties")
                || !descriptor.get("transformer_properties").isJsonObject()) {
            return;
        }
        JsonObject properties = descriptor.getAsJsonObject("transformer_properties");
        for (Map.Entry<String, JsonElement> entry : properties.entrySet()) {
            String setterName = "set" + Character.toUpperCase(entry.getKey().charAt(0))
                    + entry.getKey().substring(1);
            for (Method method : transformer.getClass().getMethods()) {
                if (!method.getName().equals(setterName) || method.getParameterCount() != 1) {
                    continue;
                }
                Object value = convertJsonValue(entry.getValue(), method.getParameterTypes()[0], null);
                method.invoke(transformer, value);
                break;
            }
        }
    }

    private void applyPartitionColors(
            Function function,
            JsonObject descriptor
    ) {
        if (!(function instanceof PartitionFunction partitionFunction)
                || !descriptor.has("partition_colors")
                || !descriptor.get("partition_colors").isJsonObject()) {
            return;
        }
        Graph graph = currentGraphModel() == null ? null : currentGraphModel().getGraph();
        if (graph == null) {
            return;
        }
        JsonObject colors = descriptor.getAsJsonObject("partition_colors");
        for (Object value : partitionFunction.getPartition().getValues(graph)) {
            JsonElement color = colors.get(String.valueOf(value));
            if (color != null) {
                partitionFunction.getPartition().setColor(value, new Color(color.getAsInt(), true));
            }
        }
    }

    private void applyFilterConfiguration(
            JsonObject descriptor,
            List<String> applied,
            List<String> warnings
    ) {
        if (!booleanValue(descriptor, "filtering", false)
                && !booleanValue(descriptor, "selecting", false)) {
            return;
        }
        JsonObject queryDescriptor = descriptor.has("query") && descriptor.get("query").isJsonObject()
                ? descriptor.getAsJsonObject("query")
                : new JsonObject();
        if (queryDescriptor.size() == 0) {
            warnings.add("No reusable filter query was captured.");
            return;
        }
        FilterController controller = Lookup.getDefault().lookup(FilterController.class);
        Query query = controller == null ? null : createFilterQuery(controller, queryDescriptor);
        if (controller == null || query == null) {
            warnings.add("The captured filter could not be reconstructed.");
            return;
        }
        controller.add(query);
        controller.setCurrentQuery(query);
        if (booleanValue(descriptor, "selecting", false)) {
            controller.selectVisible(query);
        } else {
            controller.filterVisible(query);
        }
        applied.add("filter:" + query.getName());
    }

    private Query createFilterQuery(
            FilterController controller,
            JsonObject descriptor
    ) {
        String filterClass = stringValue(descriptor, "filter_class", "");
        FilterModel model = controller.getModel(activeWorkspace);
        if (model == null) {
            return null;
        }
        Filter matchedFilter = null;
        for (FilterBuilder builder : model.getLibrary().getLookup().lookupAll(FilterBuilder.class)) {
            Filter candidate;
            try {
                candidate = builder.getFilter(activeWorkspace);
            } catch (Throwable ignored) {
                continue;
            }
            if (candidate != null && candidate.getClass().getName().equals(filterClass)) {
                matchedFilter = candidate;
                break;
            }
            if (candidate != null) {
                builder.destroy(candidate);
            }
        }
        if (matchedFilter == null) {
            return null;
        }
        JsonObject properties = descriptor.has("properties") && descriptor.get("properties").isJsonObject()
                ? descriptor.getAsJsonObject("properties")
                : new JsonObject();
        for (FilterProperty property : matchedFilter.getProperties()) {
            JsonElement value = properties.get(property.getName());
            if (value == null) {
                continue;
            }
            try {
                property.setValue(
                        convertJsonValue(value, property.getValueType(), property.getPropertyEditor())
                );
            } catch (Throwable ignored) {
            }
        }
        Query query = controller.createQuery(matchedFilter);
        query.setName(stringValue(descriptor, "name", matchedFilter.getName()));
        if (descriptor.has("children") && descriptor.get("children").isJsonArray()) {
            for (JsonElement childElement : descriptor.getAsJsonArray("children")) {
                if (!childElement.isJsonObject()) {
                    continue;
                }
                Query child = createFilterQuery(controller, childElement.getAsJsonObject());
                if (child != null) {
                    controller.setSubQuery(query, child);
                }
            }
        }
        return query;
    }

    private Map<String, Object> runLayoutCommand(JsonObject payload) throws Exception {
        List<String> applied = new ArrayList<>();
        List<String> warnings = new ArrayList<>();
        JsonObject descriptor = payload.has("layout") && payload.get("layout").isJsonObject()
                ? payload.getAsJsonObject("layout") : payload;
        applyLayoutConfiguration(descriptor, applied, warnings);
        LayoutController controller = Lookup.getDefault().lookup(LayoutController.class);
        if (controller != null && controller.canExecute()) {
            executeConfiguredLayout(controller, payload, applied, warnings);
        } else {
            warnings.add("Layout execution could not start.");
        }
        return Map.of("applied", applied, "warnings", warnings);
    }

    private Map<String, Object> runStatisticsCommand(JsonObject payload) {
        GraphModel graphModel = currentGraphModel();
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        if (graphModel == null || graph == null) {
            throw new IllegalStateException("Graph is unavailable.");
        }
        Set<String> metrics = new HashSet<>();
        if (payload.has("metrics") && payload.get("metrics").isJsonArray()) {
            for (JsonElement metric : payload.getAsJsonArray("metrics")) {
                metrics.add(metric.getAsString());
            }
        }
        boolean directed = false;
        boolean weighted = false;
        for (Edge edge : graph.getEdges()) {
            directed = directed || edge.isDirected();
            weighted = weighted || Math.abs(edge.getWeight() - 1.0) > 1e-9;
        }
        Map<String, Object> results = new LinkedHashMap<>();
        if (metrics.contains("modularity")) {
            Modularity modularity = new Modularity();
            modularity.setResolution(doubleValue(payload, "modularity_resolution", 1.0));
            modularity.setUseWeight(weighted);
            modularity.setRandom(false);
            modularity.execute(graphModel);
            results.put("modularity", modularity.getModularity());
        }
        int expensiveLimit = intValue(payload, "max_expensive_nodes", 5000);
        if (metrics.contains("graph_distance") && graph.getNodeCount() <= expensiveLimit) {
            GraphDistance distance = new GraphDistance();
            distance.setDirected(directed);
            distance.setNormalized(true);
            distance.execute(graphModel);
            results.put("diameter", distance.getDiameter());
            results.put("average_path_length", distance.getPathLength());
        } else if (metrics.contains("graph_distance")) {
            results.put("graph_distance_skipped", "node_count exceeds " + expensiveLimit);
        }
        if (metrics.contains("clustering") && graph.getNodeCount() <= expensiveLimit) {
            ClusteringCoefficient clustering = new ClusteringCoefficient();
            clustering.setDirected(directed);
            clustering.execute(graphModel);
            results.put("average_clustering", clustering.getAverageClusteringCoefficient());
        } else if (metrics.contains("clustering")) {
            results.put("clustering_skipped", "node_count exceeds " + expensiveLimit);
        }
        if (metrics.contains("pagerank")) {
            PageRank pageRank = new PageRank();
            pageRank.setDirected(directed);
            pageRank.setUseEdgeWeight(weighted);
            pageRank.execute(graphModel);
            results.put("pagerank", "computed");
        }
        return Map.of(
                "metrics", results,
                "node_count", graph.getNodeCount(),
                "edge_count", graph.getEdgeCount()
        );
    }

    private static Object convertJsonValue(
            JsonElement value,
            Class<?> targetType,
            PropertyEditor editor
    ) {
        if (value == null || value.isJsonNull()) {
            return null;
        }
        if (targetType == String.class) {
            return value.getAsString();
        }
        if (targetType == boolean.class || targetType == Boolean.class) {
            return value.getAsBoolean();
        }
        if (targetType == int.class || targetType == Integer.class) {
            return value.getAsInt();
        }
        if (targetType == long.class || targetType == Long.class) {
            return value.getAsLong();
        }
        if (targetType == float.class || targetType == Float.class) {
            return value.getAsFloat();
        }
        if (targetType == double.class || targetType == Double.class) {
            return value.getAsDouble();
        }
        if (targetType == Color.class) {
            return new Color(value.getAsInt(), true);
        }
        if (targetType.isEnum()) {
            @SuppressWarnings({"unchecked", "rawtypes"})
            Object enumValue = Enum.valueOf((Class<? extends Enum>) targetType, value.getAsString());
            return enumValue;
        }
        if (targetType.isArray() && value.isJsonArray()) {
            JsonArray values = value.getAsJsonArray();
            Class<?> componentType = targetType.getComponentType();
            Object array = Array.newInstance(componentType, values.size());
            for (int index = 0; index < values.size(); index++) {
                Array.set(array, index, convertJsonValue(values.get(index), componentType, null));
            }
            return array;
        }
        if (editor != null) {
            editor.setAsText(value.getAsString());
            return editor.getValue();
        }
        return value.getAsString();
    }

    private static String stringValue(JsonObject object, String key, String fallback) {
        return object.has(key) && !object.get(key).isJsonNull()
                ? object.get(key).getAsString() : fallback;
    }

    private static boolean booleanValue(JsonObject object, String key, boolean fallback) {
        return object.has(key) && !object.get(key).isJsonNull()
                ? object.get(key).getAsBoolean() : fallback;
    }

    private static int intValue(JsonObject object, String key, int fallback) {
        return object.has(key) && !object.get(key).isJsonNull()
                ? object.get(key).getAsInt() : fallback;
    }

    private static double doubleValue(JsonObject object, String key, double fallback) {
        return object.has(key) && !object.get(key).isJsonNull()
                ? object.get(key).getAsDouble() : fallback;
    }

    private static String normalizeName(String value) {
        return value == null ? "" : value.toLowerCase().replaceAll("[^a-z0-9]", "");
    }

    private static String simpleClassName(String value) {
        int index = value == null ? -1 : value.lastIndexOf('.');
        return index >= 0 ? value.substring(index + 1) : value;
    }

    private Map<String, Object> currentLayoutConfiguration() {
        Layout layout = layoutModel == null ? null : layoutModel.getSelectedLayout();
        if (layout == null) {
            return Map.of();
        }
        Map<String, Object> configuration = new LinkedHashMap<>();
        for (LayoutProperty layoutProperty : layout.getProperties()) {
            try {
                Object value = layoutProperty.getProperty().getValue();
                String key = layoutProperty.getCanonicalName();
                if (key == null || key.isBlank()) {
                    key = layoutProperty.getProperty().getName();
                }
                configuration.put(
                        key,
                        value instanceof Number || value instanceof Boolean ? value : String.valueOf(value)
                );
            } catch (Throwable ignored) {
                // One unreadable plugin property should not block the remaining configuration.
            }
        }
        return configuration;
    }

    private List<Map<String, Object>> availableLayoutSchema() {
        if (!layoutSchemaCache.isEmpty()) {
            return layoutSchemaCache;
        }
        List<Map<String, Object>> layouts = new ArrayList<>();
        LayoutController controller = Lookup.getDefault().lookup(LayoutController.class);
        LayoutModel model = controller == null || activeWorkspace == null
                ? null : controller.getModel(activeWorkspace);
        GraphModel graphModel = currentGraphModel();
        if (model == null) {
            return layouts;
        }
        for (LayoutBuilder builder : Lookup.getDefault().lookupAll(LayoutBuilder.class)) {
            try {
                Layout layout = model.getLayout(builder);
                if (layout == null) {
                    layout = builder.buildLayout();
                    if (graphModel != null) {
                        layout.setGraphModel(graphModel);
                    }
                }
                Map<String, Object> layoutDescriptor = new LinkedHashMap<>();
                layoutDescriptor.put("algorithm", builder.getName());
                List<Map<String, Object>> properties = new ArrayList<>();
                for (LayoutProperty layoutProperty : layout.getProperties()) {
                    Map<String, Object> propertyDescriptor = new LinkedHashMap<>();
                    String canonicalName = layoutProperty.getCanonicalName();
                    String propertyName = layoutProperty.getProperty().getName();
                    propertyDescriptor.put(
                            "key",
                            canonicalName == null || canonicalName.isBlank()
                                    ? propertyName : canonicalName
                    );
                    propertyDescriptor.put("property_name", propertyName);
                    propertyDescriptor.put(
                            "type",
                            layoutProperty.getProperty().getValueType().getName()
                    );
                    propertyDescriptor.put("writable", layoutProperty.getProperty().canWrite());
                    try {
                        Object value = layoutProperty.getProperty().getValue();
                        if (value != null) {
                            propertyDescriptor.put(
                                    "current",
                                    value instanceof Number || value instanceof Boolean
                                            ? value : String.valueOf(value)
                            );
                        }
                    } catch (Throwable ignored) {
                        // A single unreadable property must not hide the layout schema.
                    }
                    properties.add(propertyDescriptor);
                }
                layoutDescriptor.put("properties", properties);
                layouts.add(layoutDescriptor);
            } catch (Throwable error) {
                if (writer != null) {
                    writer.event("bridge_warning", Map.of(
                            "message", "Layout schema unavailable for " + builder.getName()
                                    + ": " + error
                    ));
                }
            }
        }
        layoutSchemaCache = layouts;
        return layoutSchemaCache;
    }

    private void initializeGraphObserver(Workspace workspace) {
        GraphController graphController = Lookup.getDefault().lookup(GraphController.class);
        if (graphController == null) {
            writer.event("bridge_warning", Map.of("message", "GraphController unavailable"));
            return;
        }
        GraphModel graphModel = graphController.getGraphModel(workspace);
        if (graphModel == null) {
            return;
        }
        graphObserver = graphModel.createGraphObserver(graphModel.getGraph(), true);
    }

    private void sampleActiveGraphSafely() {
        try {
            sampleActiveGraph();
        } catch (Throwable error) {
            writer.event("bridge_error", Map.of("message", error.toString()));
        }
    }

    private synchronized void sampleActiveGraph() {
        if (activeWorkspace == null || writer == null) {
            return;
        }
        GraphController graphController = Lookup.getDefault().lookup(GraphController.class);
        if (graphController == null) {
            return;
        }
        GraphModel graphModel = graphController.getGraphModel(activeWorkspace);
        if (graphModel == null) {
            return;
        }
        Graph graph = graphModel.getGraph();
        if (graph == null) {
            return;
        }
        if (semanticLegendEnabled
                && !semanticLegendShown
                && SemanticLegendTopComponent.supports(graph)) {
            SemanticLegendTopComponent.showLegend();
            semanticLegendShown = true;
            writer.event("semantic_legend_opened", Map.of(
                    "capture_level", "app_event",
                    "workspace", workspaceName(activeWorkspace)
            ));
        }
        boolean initialSnapshot = previousNodes.isEmpty() && previousEdges.isEmpty();
        boolean selectionChanged = sampleSelection(graph, graphModel);
        boolean filterChanged = sampleFilter(graphModel);
        boolean topologyChanged = false;

        if (graphObserver != null && graphObserver.hasGraphChanged()) {
            writer.event("graph_topology_changed", Map.of(
                    "capture_level", "app_state_diff",
                    "workspace", workspaceName(activeWorkspace),
                    "nodes", graph.getNodeCount(),
                    "edges", graph.getEdgeCount()
            ));
            graphObserver.getDiff();
            topologyChanged = true;
        }

        Map<String, NodeState> currentNodes = new HashMap<>();
        int moved = 0;
        int appearanceChanged = 0;
        int labelsChanged = 0;
        for (Node node : graph.getNodes()) {
            String id = String.valueOf(node.getId());
            NodeState state = NodeState.from(node);
            currentNodes.put(id, state);
            NodeState previous = previousNodes.get(id);
            if (previous == null) {
                continue;
            }
            if (state.positionChanged(previous)) {
                moved++;
            }
            if (state.appearanceChanged(previous)) {
                appearanceChanged++;
            }
            if (!Objects.equals(state.label, previous.label)) {
                labelsChanged++;
                writer.event("node_renamed", Map.of(
                        "capture_level", "app_state_diff",
                        "workspace", workspaceName(activeWorkspace),
                        "node", id,
                        "old_label", previous.label,
                        "new_label", state.label
                ));
            }
        }
        previousNodes = currentNodes;

        Map<String, EdgeState> currentEdges = new HashMap<>();
        int edgeAppearanceChanged = 0;
        int edgeLabelsChanged = 0;
        for (Edge edge : graph.getEdges()) {
            String id = String.valueOf(edge.getId());
            EdgeState state = EdgeState.from(edge);
            currentEdges.put(id, state);
            EdgeState previous = previousEdges.get(id);
            if (previous == null) {
                continue;
            }
            if (state.appearanceChanged(previous)) {
                edgeAppearanceChanged++;
            }
            if (!Objects.equals(state.label, previous.label)) {
                edgeLabelsChanged++;
            }
        }
        previousEdges = currentEdges;

        if (moved > 0) {
            writer.event("layout_position_changed", Map.of(
                    "capture_level", "state_sample",
                    "workspace", workspaceName(activeWorkspace),
                    "layout", selectedLayout,
                    "changed_nodes", moved,
                    "nodes", graph.getNodeCount(),
                    "edges", graph.getEdgeCount()
            ));
        }
        if (appearanceChanged > 0) {
            writer.event("appearance_node_changed", Map.of(
                    "capture_level", "state_sample",
                    "workspace", workspaceName(activeWorkspace),
                    "changed_nodes", appearanceChanged
            ));
        }
        if (edgeAppearanceChanged > 0) {
            writer.event("appearance_edge_changed", Map.of(
                    "capture_level", "state_sample",
                    "workspace", workspaceName(activeWorkspace),
                    "changed_edges", edgeAppearanceChanged
            ));
        }
        if (labelsChanged > 0 || edgeLabelsChanged > 0) {
            writer.event("graph_labels_changed", Map.of(
                    "capture_level", "app_state_diff",
                    "workspace", workspaceName(activeWorkspace),
                    "changed_node_labels", labelsChanged,
                    "changed_edge_labels", edgeLabelsChanged
            ));
        }
        if (initialSnapshot || selectionChanged || filterChanged || topologyChanged
                || moved > 0 || appearanceChanged > 0 || edgeAppearanceChanged > 0
                || labelsChanged > 0 || edgeLabelsChanged > 0) {
            writer.snapshot(workspaceSnapshot(graphModel, graph));
        }
    }

    private boolean sampleSelection(Graph graph, GraphModel graphModel) {
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller == null || activeWorkspace == null) {
            return false;
        }
        VisualizationModel model = controller.getModel(activeWorkspace);
        if (model == null) {
            return false;
        }
        Collection<Node> selected = model.getSelectedNodes();
        boolean nativeGroupSelection = isNativeCitationGroupSelection(model, selected);
        if (citationLockedNode != null && nativeGroupSelection) {
            releaseCitationFocusForNativeSelection("group_selection");
        }
        List<Node> explicitSelection = citationLockedNode == null || nativeGroupSelection
                ? selected == null
                        ? new ArrayList<>() : new ArrayList<>(selected)
                : new ArrayList<>(List.of(citationLockedNode));
        List<String> nodeIds = new ArrayList<>();
        Map<String, String> labels = new LinkedHashMap<>();
        for (Node node : explicitSelection) {
                String id = String.valueOf(node.getId());
                nodeIds.add(id);
                labels.put(id, node.getLabel() == null ? "" : node.getLabel());
        }
        nodeIds.sort(String::compareTo);
        if (!nodeIds.equals(previousSelection)) {
            String mode = model.isRectangleSelection()
                    ? "rectangle"
                    : model.isCustomSelection() ? "custom" : model.isDirectMouseSelection() ? "direct" : "disabled";
            Map<String, Object> payload = new LinkedHashMap<>();
            payload.put("capture_level", "state_sample");
            payload.put("workspace", workspaceName(activeWorkspace));
            payload.put("selection_mode", mode);
            payload.put("selection_origin", citationLockedNode == null ? "native" : "click_focus");
            payload.put("gesture_inference", citationLockedNode == null && "custom".equals(mode)
                    ? "selection origin unknown: custom mode may be set by a plugin" : "");
            payload.put("node_ids", nodeIds);
            payload.put("node_labels", labels);
            payload.put("selected_count", nodeIds.size());
            payload.put("subgraph", selectedSubgraph(graph, graphModel, explicitSelection));
            Map<String, Object> focusContext = focusContext(graph, explicitSelection);
            List<Node> highlighted = crossPartitionFocusEnabled
                    ? focusNodes(graph, explicitSelection) : explicitSelection;
            List<Edge> highlightedEdges = crossPartitionFocusEnabled
                    ? focusEdges(graph, explicitSelection) : List.of();
            List<String> highlightedIds = highlighted.stream()
                    .map(node -> String.valueOf(node.getId()))
                    .sorted()
                    .toList();
            List<String> highlightedEdgeIds = highlightedEdges.stream()
                    .map(edge -> String.valueOf(edge.getId()))
                    .sorted()
                    .toList();
            focusContext.put("highlighted_node_ids", highlightedIds);
            focusContext.put("highlighted_edge_ids", highlightedEdgeIds);
            focusContext.put("highlighted_edge_count", highlightedEdgeIds.size());
            applyFocusNodeLabels(highlighted);
            if (citationLockedNode != null) {
                applyCitationLockedNonOverlappingLabels(
                        model,
                        graph,
                        citationLockedNode,
                        citationLockedHoverNode
                );
            }
            payload.put("focus_context", focusContext);
            StatusDisplayer.getDefault().setStatusText(focusStatusText(focusContext));
            payload.put("active_layout", selectedLayout);
            payload.put("active_filter", currentFilterDescriptor(graphModel));
            writer.event("selection_changed", payload);
            previousSelection = new ArrayList<>(nodeIds);
            return true;
        }
        return false;
    }

    private Map<String, Object> selectNodesCommand(
            JsonObject payload,
            GraphModel graphModel,
            Graph graph
    ) {
        if (!payload.has("node_ids") || !payload.get("node_ids").isJsonArray()) {
            throw new IllegalArgumentException("select_nodes requires a node_ids array");
        }
        Map<String, Node> nodesById = new LinkedHashMap<>();
        for (Node node : graph.getNodes()) {
            nodesById.put(String.valueOf(node.getId()), node);
        }
        List<Node> selectedNodes = new ArrayList<>();
        List<String> selectedIds = new ArrayList<>();
        List<String> missingIds = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (JsonElement element : payload.getAsJsonArray("node_ids")) {
            if (selectedIds.size() >= 100 || element == null || element.isJsonNull()) {
                break;
            }
            String nodeId = element.getAsString();
            if (nodeId.isBlank() || !seen.add(nodeId)) {
                continue;
            }
            Node node = nodesById.get(nodeId);
            if (node == null) {
                missingIds.add(nodeId);
                continue;
            }
            selectedNodes.add(node);
            selectedIds.add(nodeId);
        }
        if (selectedNodes.isEmpty()) {
            throw new IllegalArgumentException("None of the requested node IDs exist in the current graph");
        }
        if (citationLockedNode != null) {
            releaseCitationFocus(false, "command_selection");
        }
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller == null) {
            throw new IllegalStateException("Gephi visualization controller is unavailable");
        }
        controller.resetSelection();
        controller.setNodeSelection(true);
        controller.setDirectMouseSelection();
        controller.selectNodes(selectedNodes.toArray(Node[]::new));
        sampleSelection(graph, graphModel);
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("selected_node_ids", selectedIds);
        result.put("selected_count", selectedIds.size());
        result.put("missing_node_ids", missingIds);
        return result;
    }

    private void sampleCitationHoverSafely() {
        try {
            sampleCitationHover();
        } catch (Throwable error) {
            if (writer != null) {
                writer.event("bridge_warning", Map.of(
                        "message", "Citation hover sampling failed: " + error
                ));
            }
        }
    }

    private synchronized void sampleCitationHover() {
        if (activeWorkspace == null) {
            clearCitationHoverLabel();
            return;
        }
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        VisualizationModel model = controller == null ? null : controller.getModel(activeWorkspace);
        Collection<Node> selected = model == null ? null : model.getSelectedNodes();
        Node node;
        if (citationLockedNode != null) {
            node = citationLockedNode;
        } else if (selected != null && selected.size() == 1) {
            node = selected.iterator().next();
        } else {
            clearCitationHoverLabel();
            return;
        }
        String type = nodeType(node);
        if (!"paper".equals(type)
                && !"patent".equals(type)
                && !type.startsWith("paper_")
                && !"science_topic".equals(type)
                && !"cpc_group".equals(type)) {
            clearCitationHoverLabel();
            return;
        }
        if (citationHoverNode != null
                && Objects.equals(citationHoverNode.getId(), node.getId())) {
            return;
        }
        clearCitationHoverLabel();
        citationHoverNode = node;
        citationHoverOriginalTextSize = node.getTextProperties().getSize();
        citationHoverOriginalVisible = node.getTextProperties().isVisible();
        citationHoverOriginalSizeMode = model == null ? null : model.getNodeLabelSizeMode();
        citationHoverOriginalScale = model == null ? 1.0f : model.getNodeLabelScale();
        citationHoverOriginalFont = model == null ? null : model.getNodeLabelFont();
        citationHoverOriginalColumns = model == null ? null : model.getNodeLabelColumns();
        citationHoverOriginalHideNonSelected = model != null && model.isHideNonSelectedNodeLabels();
        GraphController graphController = Lookup.getDefault().lookup(GraphController.class);
        GraphModel graphModel = graphController == null
                ? null : graphController.getGraphModel(activeWorkspace);
        Column hoverColumn = graphModel == null
                ? null : graphModel.getNodeTable().getColumn("hover_label");
        if (hoverColumn == null) {
            citationHoverNode = null;
            return;
        }
        if (controller != null) {
            controller.setShowNodeLabels(true);
            controller.setNodeLabelColumns(new Column[]{hoverColumn});
            controller.setHideNonSelectedNodeLabels(citationLockedNode == null);
            controller.setNodeLabelSizeMode(LabelSizeMode.SCREEN);
            controller.setNodeLabelScale(Math.max(citationHoverOriginalScale, 1.0f));
            Font baseFont = citationHoverOriginalFont == null
                    ? new Font(Font.SANS_SERIF, Font.PLAIN, 12)
                    : citationHoverOriginalFont;
            controller.setNodeLabelFont(citationInteractionFont(baseFont));
        }
        node.getTextProperties().setSize(Math.max(
                citationHoverOriginalTextSize,
                ("science_topic".equals(type) || "cpc_group".equals(type))
                        ? 1.4f : 1.25f
        ));
        node.getTextProperties().setVisible(true);
    }

    private Font citationInteractionFont(Font baseFont) {
        // Keep interaction labels at a stable, readable screen size instead
        // of inheriting an oversized bold font from the previous workspace.
        return baseFont.deriveFont(Font.PLAIN, Math.max(12f, Math.min(16f, baseFont.getSize2D())));
    }

    private Node largestCitationNode(Node[] nodes) {
        Node result = null;
        for (Node node : nodes) {
            if (!isCitationNode(node)) {
                continue;
            }
            if (result == null || node.size() > result.size()) {
                result = node;
            }
        }
        return result;
    }

    private synchronized void lockCurrentCitationSelection() {
        if (activeWorkspace == null) {
            return;
        }
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller == null) {
            return;
        }
        VisualizationModel model = controller.getModel(activeWorkspace);
        Collection<Node> selected = model == null ? null : model.getSelectedNodes();
        if (selected == null || selected.isEmpty()) {
            if (citationLockedNode != null) {
                unlockCitationFocus("canvas_click", true);
            }
            return;
        }
        boolean nativeGroupSelection = isNativeCitationGroupSelection(model, selected);
        if (nativeGroupSelection) {
            if (citationLockedNode != null) {
                releaseCitationFocusForNativeSelection("group_selection");
            }
            return;
        }
        Node target = largestCitationNode(selected.toArray(new Node[0]));
        if (target != null) {
            lockCitationFocus(target);
        }
    }

    private boolean isCitationNode(Node node) {
        String type = node == null ? "" : nodeType(node);
        return "paper".equals(type)
                || "patent".equals(type)
                || type.startsWith("paper_")
                || "science_topic".equals(type)
                || "cpc_group".equals(type);
    }

    private boolean isNativeCitationGroupSelection(VisualizationModel model, Collection<Node> selected) {
        if (selected == null || selected.isEmpty()) {
            return false;
        }
        if (model.isRectangleSelection()) {
            return true;
        }
        if (citationLockedNode == null) {
            return selected.size() > 1;
        }
        if (selected.size() == 1 && model.isDirectMouseSelection()) {
            // A new direct click is handled by lockCurrentCitationSelection.
            return false;
        }
        GraphModel graphModel = currentGraphModel();
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        if (graph == null) {
            return true;
        }
        Set<String> automatic = new HashSet<>();
        for (Node node : citationLockedNeighborhood(graph, citationLockedNode)) {
            automatic.add(String.valueOf(node.getId()));
        }
        Set<String> actual = new HashSet<>();
        for (Node node : selected) {
            actual.add(String.valueOf(node.getId()));
        }
        // selectNodes/selectEdges switch Gephi into CUSTOM mode, including when
        // this bridge highlights a clicked node's neighborhood. Mode alone is
        // therefore not evidence of a user brush. Compare unique IDs instead;
        // native collections can also repeat the focus when it has a self-loop.
        return !automatic.equals(actual);
    }

    private synchronized void lockCitationFocus(Node focus) {
        if (activeWorkspace == null || focus == null || !isCitationNode(focus)) {
            return;
        }
        if (citationLockedNode != null
                && Objects.equals(citationLockedNode.getId(), focus.getId())) {
            return;
        }
        boolean switching = citationLockedNode != null;
        boolean resumeLayout = citationLockedLayoutWasRunning;
        float originalEdgeScale = citationLockedOriginalEdgeScale;
        boolean originalHideNonSelectedEdges = citationLockedOriginalHideNonSelectedEdges;
        if (switching) {
            releaseCitationFocus(false, "node_switch");
            citationLockedLayoutWasRunning = resumeLayout;
            citationLockedOriginalEdgeScale = originalEdgeScale;
            citationLockedOriginalHideNonSelectedEdges = originalHideNonSelectedEdges;
        } else {
            LayoutController layoutController = Lookup.getDefault().lookup(LayoutController.class);
            citationLockedLayoutWasRunning = layoutController != null && layoutController.canStop();
            if (citationLockedLayoutWasRunning) {
                layoutController.stopLayout();
            }
        }

        GraphModel graphModel = currentGraphModel();
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (graph == null || controller == null) {
            citationLockedLayoutWasRunning = false;
            return;
        }
        VisualizationModel visualizationModel = controller.getModel(activeWorkspace);
        if (!switching && visualizationModel != null) {
            citationLockedOriginalEdgeScale = visualizationModel.getEdgeScale();
            citationLockedOriginalHideNonSelectedEdges = visualizationModel.isHideNonSelectedEdges();
        }
        citationLockedNode = focus;
        clearCitationHoverLabel();
        captureCitationLockedLabelVisibility(graph);
        controller.setDirectMouseSelection();
        controller.setNodeSelection(true);
        controller.selectNodes(citationLockedNeighborhood(graph, focus));
        controller.selectEdges(graph.getEdges(focus).toArray());
        sampleCitationHover();
        refreshCitationLockedPresentation(controller, graph, focus);
        if (interactionExecutor != null) {
            interactionExecutor.schedule(() -> {
                synchronized (Installer.this) {
                    if (citationLockedNode != null
                            && Objects.equals(citationLockedNode.getId(), focus.getId())) {
                        refreshCitationLockedPresentation(controller, graph, focus);
                    }
                }
            }, 140, TimeUnit.MILLISECONDS);
        }
        if (writer != null) {
            writer.event(switching ? "citation_focus_switched" : "citation_focus_locked", Map.of(
                    "capture_level", "app_event",
                    "workspace", workspaceName(activeWorkspace),
                    "node_id", String.valueOf(focus.getId()),
                    "node_ids", List.of(String.valueOf(focus.getId())),
                    "node_label", focus.getLabel() == null ? "" : focus.getLabel(),
                    "node_type", nodeType(focus),
                    "neighbor_count", citationNeighborCount(graph, focus),
                    "connector_count", graph.getDegree(focus)
            ));
        }
    }

    private int citationNeighborCount(Graph graph, Node focus) {
        Set<String> neighbors = new HashSet<>();
        for (Node node : graph.getNeighbors(focus)) {
            if (!Objects.equals(node.getId(), focus.getId())) {
                neighbors.add(String.valueOf(node.getId()));
            }
        }
        return neighbors.size();
    }

    private Node[] citationLockedNeighborhood(Graph graph, Node focus) {
        Map<String, Node> nodes = new LinkedHashMap<>();
        nodes.put(String.valueOf(focus.getId()), focus);
        for (Node neighbor : graph.getNeighbors(focus)) {
            nodes.put(String.valueOf(neighbor.getId()), neighbor);
        }
        return nodes.values().toArray(Node[]::new);
    }

    private void captureCitationLockedLabelVisibility(Graph graph) {
        citationLockedOriginalLabelVisibility.clear();
        for (Node node : graph.getNodes()) {
            citationLockedOriginalLabelVisibility.put(
                    String.valueOf(node.getId()),
                    node.getTextProperties().isVisible()
            );
        }
    }

    private void restoreCitationLockedLabelVisibility() {
        if (citationLockedOriginalLabelVisibility.isEmpty()) {
            return;
        }
        GraphModel graphModel = currentGraphModel();
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        if (graph != null) {
            for (Node node : graph.getNodes()) {
                Boolean visible = citationLockedOriginalLabelVisibility.get(
                        String.valueOf(node.getId())
                );
                if (visible != null) {
                    node.getTextProperties().setVisible(visible);
                }
            }
        }
        citationLockedOriginalLabelVisibility.clear();
    }

    private void applyCitationLockedNonOverlappingLabels(
            VisualizationModel model,
            Graph graph,
            Node focus,
            Node hovered
    ) {
        if (model == null || graph == null || focus == null) {
            return;
        }
        GraphModel graphModel = currentGraphModel();
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        Column displayColumn = graphModel == null ? null
                : graphModel.getNodeTable().getColumn(hovered == null ? "id" : "hover_label");
        if (displayColumn != null && controller != null) {
            Column[] columns = model.getNodeLabelColumns();
            if (columns == null || columns.length != 1 || columns[0] != displayColumn) {
                controller.setNodeLabelColumns(new Column[]{displayColumn});
            }
        }
        if (hovered != null) {
            // Label columns are global in Gephi. Expand only the hovered label,
            // then restore the compact ID labels as soon as the pointer leaves.
            for (Node node : graph.getNodes()) {
                node.getTextProperties().setVisible(Objects.equals(node.getId(), hovered.getId()));
            }
            return;
        }
        Map<String, Node> candidatesById = new LinkedHashMap<>();
        if (hovered != null) {
            candidatesById.put(String.valueOf(hovered.getId()), hovered);
        }
        candidatesById.put(String.valueOf(focus.getId()), focus);
        for (Node neighbor : graph.getNeighbors(focus)) {
            candidatesById.put(String.valueOf(neighbor.getId()), neighbor);
        }
        List<Node> candidates = new ArrayList<>(candidatesById.values());
        candidates.sort((left, right) -> Double.compare(
                citationLabelPriority(graph, focus, hovered, right),
                citationLabelPriority(graph, focus, hovered, left)
        ));

        for (Node node : graph.getNodes()) {
            node.getTextProperties().setVisible(false);
        }
        List<Rectangle2D> occupied = new ArrayList<>();
        for (Node node : candidates) {
            Rectangle2D bounds = citationLabelBounds(model, graph, node);
            if (bounds == null || overlapsAny(bounds, occupied)) {
                continue;
            }
            node.getTextProperties().setVisible(true);
            occupied.add(bounds);
        }
    }

    private double citationLabelPriority(
            Graph graph,
            Node focus,
            Node hovered,
            Node candidate
    ) {
        if (hovered != null && Objects.equals(candidate.getId(), hovered.getId())) {
            return Double.POSITIVE_INFINITY;
        }
        if (Objects.equals(candidate.getId(), focus.getId())) {
            return Double.MAX_VALUE;
        }
        double connectorWeight = 0.0;
        for (Edge edge : graph.getEdges(focus, candidate)) {
            connectorWeight += Math.max(0.0, edge.getWeight());
        }
        double priorityBoost = isPriorityNodeLabel(candidate) ? 1_000_000.0 : 0.0;
        return priorityBoost + connectorWeight * 1_000.0 + candidate.size();
    }

    private Rectangle2D citationLabelBounds(
            VisualizationModel model,
            Graph graph,
            Node node
    ) {
        String label = model.getNodeLabel(node, graph.getView());
        if (label == null || label.isBlank()) {
            return null;
        }
        Font font = model.getNodeLabelFont();
        if (font == null) {
            font = new Font(Font.SANS_SERIF, Font.BOLD, 14);
        }
        FontRenderContext context = new FontRenderContext(null, true, true);
        Rectangle2D textBounds = font.getStringBounds(label, context);
        double zoom = Math.max(1.0e-5, model.getZoom());
        double labelScale = Math.max(0.01, model.getNodeLabelScale())
                * Math.sqrt(Math.max(0.01, node.getTextProperties().getSize()))
                / zoom;
        double padding = 8.0 / zoom;
        double width = Math.max(1.0, textBounds.getWidth() * labelScale) + padding;
        double height = Math.max(1.0, textBounds.getHeight() * labelScale) + padding;
        return new Rectangle2D.Double(
                node.x() - width / 2.0,
                node.y() - height / 2.0,
                width,
                height
        );
    }

    private boolean overlapsAny(Rectangle2D candidate, List<Rectangle2D> occupied) {
        for (Rectangle2D bounds : occupied) {
            if (candidate.intersects(bounds)) {
                return true;
            }
        }
        return false;
    }

    private void refreshCitationLockedPresentation(
            VisualizationController controller,
            Graph graph,
            Node focus
    ) {
        controller.setDirectMouseSelection();
        controller.setNodeSelection(true);
        controller.setAutoSelectNeighbors(true);
        controller.setLightenNonSelectedAuto(true);
        controller.setHideNonSelectedEdges(true);
        // Selection retains the existing edge encoding and width; dark, thick
        // selection edges obscure colored nodes in dense neighborhoods.
        controller.setEdgeSelectionColor(false);
        controller.setEdgeScale(citationLockedOriginalEdgeScale);
        controller.selectNodes(citationLockedNeighborhood(graph, focus));
        controller.selectEdges(graph.getEdges(focus).toArray());
        controller.setHideNonSelectedNodeLabels(false);
        controller.setAvoidNodeLabelOverlap(true);
        VisualizationModel model = controller.getModel(activeWorkspace);
        applyCitationLockedNonOverlappingLabels(model, graph, focus, citationLockedHoverNode);
        frameCitationLockedNeighborhood(
                controller,
                model,
                graph,
                focus
        );
        // SCREEN-sized text occupies a different world-space rectangle after
        // framing. Re-evaluate collision bounds using the resulting zoom.
        applyCitationLockedNonOverlappingLabels(model, graph, focus, citationLockedHoverNode);
    }

    private synchronized void updateCitationLockedHoverLabel(float worldX, float worldY) {
        if (citationLockedNode == null || activeWorkspace == null) {
            clearCitationLockedHoverLabel();
            return;
        }
        GraphModel graphModel = currentGraphModel();
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        VisualizationModel model = controller == null ? null : controller.getModel(activeWorkspace);
        if (graph == null || model == null) {
            clearCitationLockedHoverLabel();
            return;
        }
        float nodeScale = Math.max(1.0f, model.getNodeScale());
        Node hovered = null;
        double bestDistance = Double.POSITIVE_INFINITY;
        for (Node node : graph.getNodes()) {
            if (!isCitationNode(node)) {
                continue;
            }
            float radius = Math.max(2.0f, node.size() * nodeScale);
            double dx = worldX - node.x();
            double dy = worldY - node.y();
            double normalizedDistance = (dx * dx + dy * dy) / (radius * radius);
            if (normalizedDistance <= 1.0 && normalizedDistance < bestDistance) {
                hovered = node;
                bestDistance = normalizedDistance;
            }
        }
        if (citationLockedHoverNode != null && hovered != null
                && Objects.equals(citationLockedHoverNode.getId(), hovered.getId())) {
            return;
        }
        clearCitationLockedHoverLabel();
        if (hovered == null) {
            return;
        }
        citationLockedHoverNode = hovered;
        citationLockedHoverOriginalTextSize = hovered.getTextProperties().getSize();
        citationLockedHoverOriginalVisible = hovered.getTextProperties().isVisible();
        hovered.getTextProperties().setSize(Math.max(
                citationLockedHoverOriginalTextSize,
                ("science_topic".equals(nodeType(hovered)) || "cpc_group".equals(nodeType(hovered)))
                        ? 1.4f : 1.25f
        ));
        hovered.getTextProperties().setVisible(true);
        controller.setHideNonSelectedNodeLabels(false);
        controller.setAvoidNodeLabelOverlap(true);
        applyCitationLockedNonOverlappingLabels(
                model,
                graph,
                citationLockedNode,
                hovered
        );
        if (writer != null) {
            writer.event("citation_locked_hover_label", Map.of(
                    "capture_level", "app_event",
                    "workspace", workspaceName(activeWorkspace),
                    "locked_node_id", String.valueOf(citationLockedNode.getId()),
                    "hovered_node_id", String.valueOf(hovered.getId()),
                    "selection_changed", false
            ));
        }
    }

    private void clearCitationLockedHoverLabel() {
        if (citationLockedHoverNode == null) {
            return;
        }
        try {
            citationLockedHoverNode.getTextProperties().setSize(
                    citationLockedHoverOriginalTextSize
            );
            citationLockedHoverNode.getTextProperties().setVisible(
                    citationLockedHoverOriginalVisible
            );
        } catch (RuntimeException ignored) {
            // The graph may have been replaced while the pointer was moving.
        }
        citationLockedHoverNode = null;
        citationLockedHoverOriginalTextSize = 1.0f;
        citationLockedHoverOriginalVisible = false;
        if (citationLockedNode != null && activeWorkspace != null) {
            GraphModel graphModel = currentGraphModel();
            Graph graph = graphModel == null ? null : graphModel.getGraph();
            VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
            VisualizationModel model = controller == null
                    ? null : controller.getModel(activeWorkspace);
            applyCitationLockedNonOverlappingLabels(
                    model,
                    graph,
                    citationLockedNode,
                    null
            );
        }
    }

    private void frameCitationLockedNeighborhood(
            VisualizationController controller,
            VisualizationModel model,
            Graph graph,
            Node focus
    ) {
        if (graph == null) {
            return;
        }
        List<Node> neighborhood = new ArrayList<>();
        neighborhood.add(focus);
        for (Node neighbor : graph.getNeighbors(focus)) {
            neighborhood.add(neighbor);
        }
        float nodeScale = model == null
                ? 1.0f : Math.max(1.0f, model.getNodeScale());
        float minX = Float.POSITIVE_INFINITY;
        float maxX = Float.NEGATIVE_INFINITY;
        float minY = Float.POSITIVE_INFINITY;
        float maxY = Float.NEGATIVE_INFINITY;
        for (Node node : neighborhood) {
            float radius = Math.max(1.0f, node.size() * nodeScale);
            minX = Math.min(minX, node.x() - radius);
            maxX = Math.max(maxX, node.x() + radius);
            minY = Math.min(minY, node.y() - radius);
            maxY = Math.max(maxY, node.y() + radius);
            if (model != null && node.getTextProperties().isVisible()) {
                Rectangle2D labelBounds = citationLabelBounds(model, graph, node);
                if (labelBounds != null) {
                    minX = Math.min(minX, (float) labelBounds.getMinX());
                    maxX = Math.max(maxX, (float) labelBounds.getMaxX());
                    minY = Math.min(minY, (float) labelBounds.getMinY());
                    maxY = Math.max(maxY, (float) labelBounds.getMaxY());
                }
            }
        }
        if (!Float.isFinite(minX) || !Float.isFinite(maxX)
                || !Float.isFinite(minY) || !Float.isFinite(maxY)) {
            return;
        }
        float width = Math.max(240.0f, maxX - minX);
        float height = Math.max(240.0f, maxY - minY);
        float padding = Math.max(80.0f, Math.max(width, height) * 0.12f);
        controller.centerOn(
                (minX + maxX) / 2.0f,
                (minY + maxY) / 2.0f,
                width + 2.0f * padding,
                height + 2.0f * padding
        );
        if (writer != null) {
            writer.event("citation_focus_framed", Map.of(
                    "capture_level", "app_event",
                    "workspace", workspaceName(activeWorkspace),
                    "node_id", String.valueOf(focus.getId()),
                    "neighbor_count", Math.max(0, neighborhood.size() - 1),
                    "connector_count", graph.getDegree(focus)
            ));
        }
    }

    private synchronized void unlockCitationFocus(String reason, boolean restoreFullView) {
        if (citationLockedNode == null) {
            return;
        }
        releaseCitationFocus(restoreFullView, reason);
        if (citationLockedLayoutWasRunning) {
            LayoutController layoutController = Lookup.getDefault().lookup(LayoutController.class);
            if (layoutController != null && layoutController.canExecute()) {
                layoutController.executeLayout();
            }
        }
        citationLockedLayoutWasRunning = false;
    }

    private void releaseCitationFocus(boolean restoreFullView, String reason) {
        releaseCitationFocus(restoreFullView, reason, false);
    }

    private void releaseCitationFocusForNativeSelection(String reason) {
        boolean resumeLayout = citationLockedLayoutWasRunning;
        releaseCitationFocus(false, reason, true);
        if (resumeLayout) {
            LayoutController layoutController = Lookup.getDefault().lookup(LayoutController.class);
            if (layoutController != null && layoutController.canExecute()) {
                layoutController.executeLayout();
            }
        }
        citationLockedLayoutWasRunning = false;
    }

    private void releaseCitationFocus(
            boolean restoreFullView,
            String reason,
            boolean preserveNativeSelection
    ) {
        String nodeId = citationLockedNode == null ? "" : String.valueOf(citationLockedNode.getId());
        clearCitationLockedHoverLabel();
        clearCitationHoverLabel();
        restoreCitationLockedLabelVisibility();
        citationLockedNode = null;
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller != null && activeWorkspace != null) {
            if (!preserveNativeSelection) {
                controller.resetSelection();
                controller.setNodeSelection(true);
                controller.setDirectMouseSelection();
            }
            controller.setHideNonSelectedEdges(citationLockedOriginalHideNonSelectedEdges);
            controller.setEdgeScale(citationLockedOriginalEdgeScale);
            if (restoreFullView) {
                controller.centerOnGraph();
            }
        }
        if (writer != null) {
            writer.event("citation_focus_unlocked", Map.of(
                    "capture_level", "app_event",
                    "workspace", workspaceName(activeWorkspace),
                    "node_id", nodeId,
                    "reason", reason,
                    "full_view_restored", restoreFullView,
                    "native_selection_preserved", preserveNativeSelection
            ));
        }
        citationLockedOriginalEdgeScale = 1.0f;
        citationLockedOriginalHideNonSelectedEdges = false;
    }

    private void clearCitationHoverLabel() {
        if (citationHoverNode == null) {
            return;
        }
        try {
            citationHoverNode.getTextProperties().setSize(citationHoverOriginalTextSize);
            citationHoverNode.getTextProperties().setVisible(citationHoverOriginalVisible);
        } catch (RuntimeException ignored) {
            // The source graph may already have been closed.
        }
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        if (controller != null && activeWorkspace != null) {
            if (citationHoverOriginalSizeMode != null) {
                controller.setNodeLabelSizeMode(citationHoverOriginalSizeMode);
            }
            if (citationHoverOriginalColumns != null) {
                controller.setNodeLabelColumns(citationHoverOriginalColumns);
            }
            controller.setHideNonSelectedNodeLabels(citationHoverOriginalHideNonSelected);
            controller.setNodeLabelScale(citationHoverOriginalScale);
            if (citationHoverOriginalFont != null) {
                controller.setNodeLabelFont(citationHoverOriginalFont);
            }
        }
        citationHoverNode = null;
        citationHoverOriginalTextSize = 1.0f;
        citationHoverOriginalVisible = false;
        citationHoverOriginalSizeMode = null;
        citationHoverOriginalScale = 1.0f;
        citationHoverOriginalFont = null;
        citationHoverOriginalColumns = null;
        citationHoverOriginalHideNonSelected = false;
    }

    private String displayValue(Object value, String fallback) {
        if (value == null || String.valueOf(value).isBlank()) {
            return fallback == null ? "" : fallback;
        }
        return String.valueOf(value);
    }

    private boolean sampleFilter(GraphModel graphModel) {
        FilterController controller = Lookup.getDefault().lookup(FilterController.class);
        if (controller == null || activeWorkspace == null) {
            return false;
        }
        FilterModel model = controller.getModel(activeWorkspace);
        Query query = model == null ? null : model.getCurrentQuery();
        String queryName = query == null ? "" : query.getName();
        Map<String, Object> properties = new LinkedHashMap<>();
        if (query != null) {
            for (int index = 0; index < query.getPropertiesCount(); index++) {
                properties.put(query.getPropertyName(index), String.valueOf(query.getPropertyValue(index)));
            }
        }
        Graph visibleGraph = graphModel.getGraphVisible();
        List<String> visibleNodeIds = new ArrayList<>();
        List<String> visibleEdgeIds = new ArrayList<>();
        if (visibleGraph != null) {
            for (Node node : visibleGraph.getNodes()) {
                visibleNodeIds.add(String.valueOf(node.getId()));
            }
            for (Edge edge : visibleGraph.getEdges()) {
                visibleEdgeIds.add(String.valueOf(edge.getId()));
            }
        }
        visibleNodeIds.sort(String::compareTo);
        visibleEdgeIds.sort(String::compareTo);
        String state = queryName + "|" + (model != null && model.isFiltering()) + "|"
                + (model != null && model.isSelecting()) + "|" + properties + "|"
                + visibleNodeIds + "|" + visibleEdgeIds;
        if (!state.equals(previousFilterState)) {
            Map<String, Object> payload = new LinkedHashMap<>();
            payload.put("capture_level", "state_sample");
            payload.put("workspace", workspaceName(activeWorkspace));
            payload.put("query", queryName);
            payload.put("filtering", model != null && model.isFiltering());
            payload.put("selecting", model != null && model.isSelecting());
            payload.put("properties", properties);
            payload.put("query_tree", queryDescriptor(query));
            payload.put("visible_node_count", visibleNodeIds.size());
            payload.put("visible_edge_count", visibleEdgeIds.size());
            payload.put("filtered_out_node_count", Math.max(0, graphModel.getGraph().getNodeCount() - visibleNodeIds.size()));
            payload.put("filtered_out_edge_count", Math.max(0, graphModel.getGraph().getEdgeCount() - visibleEdgeIds.size()));
            payload.put("visible_node_ids", visibleNodeIds);
            payload.put("visible_edge_ids", visibleEdgeIds);
            writer.event("filter_changed", payload);
            previousFilterState = state;
            return true;
        }
        return false;
    }

    private Map<String, Object> selectedSubgraph(
            Graph graph,
            GraphModel graphModel,
            Collection<Node> selected
    ) {
        Set<String> selectedIds = new HashSet<>();
        List<Map<String, Object>> nodes = new ArrayList<>();
        if (selected != null) {
            for (Node node : selected) {
                selectedIds.add(String.valueOf(node.getId()));
                nodes.add(nodeRecord(graph, node));
            }
        }
        List<Map<String, Object>> internalEdges = new ArrayList<>();
        List<Map<String, Object>> boundaryEdges = new ArrayList<>();
        Set<String> neighborIds = new HashSet<>();
        for (Edge edge : graph.getEdges()) {
            String source = String.valueOf(edge.getSource().getId());
            String target = String.valueOf(edge.getTarget().getId());
            boolean sourceSelected = selectedIds.contains(source);
            boolean targetSelected = selectedIds.contains(target);
            if (sourceSelected && targetSelected) {
                internalEdges.add(edgeRecord(edge));
            } else if (sourceSelected || targetSelected) {
                boundaryEdges.add(edgeRecord(edge));
                neighborIds.add(sourceSelected ? target : source);
            }
        }
        List<String> sortedNeighbors = new ArrayList<>(neighborIds);
        sortedNeighbors.sort(String::compareTo);
        Map<String, Object> subgraph = new LinkedHashMap<>();
        subgraph.put("nodes", nodes);
        subgraph.put("internal_edges", internalEdges);
        subgraph.put("boundary_edges", boundaryEdges);
        subgraph.put("neighbor_ids", sortedNeighbors);
        subgraph.put("node_count", nodes.size());
        subgraph.put("internal_edge_count", internalEdges.size());
        subgraph.put("boundary_edge_count", boundaryEdges.size());
        return subgraph;
    }

    private Object attributeValue(org.gephi.graph.api.Element element, String... names) {
        for (String name : names) {
            try {
                Object value = element.getAttribute(name);
                if (value != null) {
                    return value;
                }
            } catch (RuntimeException ignored) {
                // Attribute is not present in this graph schema.
            }
            for (Column column : element.getAttributeColumns()) {
                if (name.equals(column.getId()) || name.equals(column.getTitle())) {
                    Object value = element.getAttribute(column);
                    if (value != null) {
                        return value;
                    }
                }
            }
        }
        return null;
    }

    private boolean truthy(Object value) {
        if (value instanceof Boolean booleanValue) {
            return booleanValue;
        }
        if (value instanceof Number numberValue) {
            return numberValue.doubleValue() != 0.0;
        }
        return value != null && Set.of("true", "1", "yes").contains(
                String.valueOf(value).trim().toLowerCase()
        );
    }

    private String nodeType(Node node) {
        Object value = attributeValue(node, "node_type");
        return value == null ? "" : String.valueOf(value);
    }

    private boolean isScienceNode(Node node) {
        String type = nodeType(node);
        return "science_topic".equals(type) || "science_field".equals(type);
    }

    private boolean isTechnologyNode(Node node) {
        String type = nodeType(node);
        return "cpc_group".equals(type) || "cpc_subclass".equals(type);
    }

    private boolean isPriorityNodeLabel(Node node) {
        Object value = attributeValue(node, "label_priority");
        if (value instanceof Number number) {
            return number.doubleValue() > 0.0;
        }
        return "true".equalsIgnoreCase(String.valueOf(value))
                || "1".equals(String.valueOf(value));
    }

    private void applyFocusNodeLabels(Collection<Node> focused) {
        if (activeWorkspace == null) {
            return;
        }
        GraphController graphController = Lookup.getDefault().lookup(GraphController.class);
        GraphModel graphModel = graphController == null
                ? null : graphController.getGraphModel(activeWorkspace);
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        if (graph == null) {
            return;
        }
        Set<String> focusedIds = new HashSet<>();
        for (Node node : focused) {
            focusedIds.add(String.valueOf(node.getId()));
        }
        for (Node node : graph.getNodes()) {
            boolean visible = !priorityNodeLabelsEnabled
                    || isPriorityNodeLabel(node)
                    || focusedIds.contains(String.valueOf(node.getId()));
            node.getTextProperties().setVisible(visible);
        }
    }

    private boolean isCrossPartitionCitation(Edge edge) {
        Object value = attributeValue(edge, "edge_type", "citation_relation");
        return "patent_paper".equals(String.valueOf(value));
    }

    private List<Node> focusNodes(Graph graph, Collection<Node> selected) {
        Map<String, Node> focused = new LinkedHashMap<>();
        Set<String> selectedIds = new HashSet<>();
        for (Node node : selected) {
            String id = String.valueOf(node.getId());
            selectedIds.add(id);
            focused.put(id, node);
        }
        for (Edge edge : graph.getEdges()) {
            if (!isCrossPartitionCitation(edge)) {
                continue;
            }
            Node source = edge.getSource();
            Node target = edge.getTarget();
            String sourceId = String.valueOf(source.getId());
            String targetId = String.valueOf(target.getId());
            if (selectedIds.contains(sourceId)
                    && isScienceNode(source)
                    && isTechnologyNode(target)) {
                focused.put(targetId, target);
            } else if (selectedIds.contains(targetId)
                    && isTechnologyNode(target)
                    && isScienceNode(source)) {
                focused.put(sourceId, source);
            }
        }
        return new ArrayList<>(focused.values());
    }

    private List<Edge> focusEdges(Graph graph, Collection<Node> selected) {
        Set<String> selectedIds = new HashSet<>();
        for (Node node : selected) {
            selectedIds.add(String.valueOf(node.getId()));
        }
        List<Edge> focused = new ArrayList<>();
        for (Edge edge : graph.getEdges()) {
            if (!isCrossPartitionCitation(edge)) {
                continue;
            }
            String sourceId = String.valueOf(edge.getSource().getId());
            String targetId = String.valueOf(edge.getTarget().getId());
            if (selectedIds.contains(sourceId) || selectedIds.contains(targetId)) {
                focused.add(edge);
            }
        }
        return focused;
    }

    private Map<String, Object> focusNodeSummary(Node node) {
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("id", String.valueOf(node.getId()));
        summary.put("label", node.getLabel() == null ? "" : node.getLabel());
        summary.put("node_type", nodeType(node));
        summary.put("paper_count", attributeValue(node, "paper_count"));
        summary.put("patent_count", attributeValue(node, "patent_count"));
        summary.put("citation_weight", attributeValue(node, "fractional_weight"));
        summary.put("semantic_group", attributeValue(node, "semantic_group"));
        summary.put("domain", attributeValue(node, "domain"));
        summary.put("topic_id", attributeValue(node, "topic_id"));
        summary.put("cpc_section", attributeValue(node, "cpc_section"));
        summary.put("raw_link_count", attributeValue(node, "raw_link_count"));
        summary.put("full_title", attributeValue(node, "full_title"));
        summary.put("authors", attributeValue(node, "authors"));
        summary.put("global_citations", attributeValue(node, "global_citations"));
        summary.put("within_network_degree", attributeValue(node, "within_network_degree"));
        summary.put("cpc_group", attributeValue(node, "cpc_group"));
        summary.put("target_paper_count", attributeValue(node, "target_paper_count"));
        return summary;
    }

    private Map<String, Object> relatedNodeSummary(Node node) {
        return Map.of(
                "id", String.valueOf(node.getId()),
                "label", node.getLabel() == null ? "" : node.getLabel(),
                "semantic_group", String.valueOf(attributeValue(node, "semantic_group"))
        );
    }

    private Map<String, Object> focusContext(Graph graph, Collection<Node> selected) {
        Set<String> selectedIds = new HashSet<>();
        List<Map<String, Object>> metrics = new ArrayList<>();
        for (Node node : selected) {
            selectedIds.add(String.valueOf(node.getId()));
            metrics.add(focusNodeSummary(node));
        }
        Map<String, Map<String, Object>> science = new LinkedHashMap<>();
        Map<String, Map<String, Object>> technology = new LinkedHashMap<>();
        int relationEdges = 0;
        for (Edge edge : graph.getEdges()) {
            if (!isCrossPartitionCitation(edge)) {
                continue;
            }
            Node source = edge.getSource();
            Node target = edge.getTarget();
            boolean sourceSelected = selectedIds.contains(String.valueOf(source.getId()));
            boolean targetSelected = selectedIds.contains(String.valueOf(target.getId()));
            if (!sourceSelected && !targetSelected) {
                continue;
            }
            relationEdges++;
            Node related = sourceSelected ? target : source;
            String relatedId = String.valueOf(related.getId());
            if (isScienceNode(related)) {
                science.put(relatedId, relatedNodeSummary(related));
            } else if (isTechnologyNode(related)) {
                technology.put(relatedId, relatedNodeSummary(related));
            }
        }
        Map<String, Object> context = new LinkedHashMap<>();
        context.put("active", !selectedIds.isEmpty());
        context.put("focus_node_metrics", metrics);
        context.put("related_science_topics", new ArrayList<>(science.values()));
        context.put("related_cpc_groups", new ArrayList<>(technology.values()));
        context.put("cross_relation_edge_count", relationEdges);
        context.put("unrelated_elements", "faded_not_hidden");
        return context;
    }

    private double numberValue(Object value) {
        if (value instanceof Number number) {
            return number.doubleValue();
        }
        try {
            return Double.parseDouble(String.valueOf(value));
        } catch (NumberFormatException exception) {
            return 0.0;
        }
    }

    @SuppressWarnings("unchecked")
    private String focusStatusText(Map<String, Object> context) {
        List<Map<String, Object>> metrics =
                (List<Map<String, Object>>) context.get("focus_node_metrics");
        if (metrics == null || metrics.isEmpty()) {
            return "Focus cleared: all science and technology relationships are visible.";
        }
        if (metrics.size() == 1) {
            Map<String, Object> node = metrics.get(0);
            if ("paper".equals(String.valueOf(node.get("node_type")))) {
                return String.format(
                        "%s | authors %s | global citations %s | network links %s",
                        displayValue(node.get("full_title"), String.valueOf(node.get("label"))),
                        displayValue(node.get("authors"), "not available"),
                        displayValue(node.get("global_citations"), "0"),
                        displayValue(node.get("within_network_degree"), "0")
                );
            }
            if ("patent".equals(String.valueOf(node.get("node_type")))) {
                return String.format(
                        "%s | CPC %s | linked papers %s | network links %s",
                        String.valueOf(node.get("label")),
                        displayValue(node.get("cpc_group"), "not available"),
                        displayValue(node.get("target_paper_count"), "0"),
                        displayValue(node.get("within_network_degree"), "0")
                );
            }
            if ("science_topic".equals(String.valueOf(node.get("node_type")))) {
                return String.format(
                        "%s | OpenAlex topic %s | domain %s | papers %s | raw citation pairs %s",
                        node.get("label"),
                        displayValue(node.get("topic_id"), "not available"),
                        displayValue(node.get("domain"), "Unknown"),
                        displayValue(node.get("paper_count"), "0"),
                        displayValue(node.get("raw_link_count"), "0")
                );
            }
            if ("cpc_group".equals(String.valueOf(node.get("node_type")))) {
                return String.format(
                        "CPC %s | section %s | patents %s | raw citation pairs %s",
                        displayValue(node.get("cpc_group"), String.valueOf(node.get("label"))),
                        displayValue(node.get("cpc_section"), "Unknown"),
                        displayValue(node.get("patent_count"), "0"),
                        displayValue(node.get("raw_link_count"), "0")
                );
            }
            return String.format(
                    "%s | papers %s | patents %s | citation weight %.2f",
                    node.get("label"),
                    String.valueOf(node.get("paper_count")),
                    String.valueOf(node.get("patent_count")),
                    numberValue(node.get("citation_weight"))
            );
        }
        double totalWeight = metrics.stream()
                .mapToDouble(node -> numberValue(node.get("citation_weight")))
                .sum();
        int scienceCount = ((List<?>) context.get("related_science_topics")).size();
        int technologyCount = ((List<?>) context.get("related_cpc_groups")).size();
        return String.format(
                "Focus: %d nodes | related science %d | related CPC %d | citation weight %.2f",
                metrics.size(), scienceCount, technologyCount, totalWeight
        );
    }

    private Map<String, Object> queryDescriptor(Query query) {
        if (query == null) {
            return Map.of();
        }
        Map<String, Object> descriptor = new LinkedHashMap<>();
        descriptor.put("name", query.getName() == null ? "" : query.getName());
        descriptor.put("filter_class", query.getFilter() == null ? "" : query.getFilter().getClass().getName());
        Map<String, Object> properties = new LinkedHashMap<>();
        for (int index = 0; index < query.getPropertiesCount(); index++) {
            properties.put(query.getPropertyName(index), String.valueOf(query.getPropertyValue(index)));
        }
        descriptor.put("properties", properties);
        List<Map<String, Object>> children = new ArrayList<>();
        for (Query child : query.getChildren()) {
            children.add(queryDescriptor(child));
        }
        descriptor.put("children", children);
        return descriptor;
    }

    private Map<String, Object> currentFilterDescriptor(GraphModel graphModel) {
        FilterController controller = Lookup.getDefault().lookup(FilterController.class);
        FilterModel model = controller == null || activeWorkspace == null ? null : controller.getModel(activeWorkspace);
        Graph visible = graphModel.getGraphVisible();
        Map<String, Object> descriptor = new LinkedHashMap<>();
        descriptor.put("filtering", model != null && model.isFiltering());
        descriptor.put("selecting", model != null && model.isSelecting());
        descriptor.put("query", queryDescriptor(model == null ? null : model.getCurrentQuery()));
        descriptor.put("visible_node_count", visible == null ? 0 : visible.getNodeCount());
        descriptor.put("visible_edge_count", visible == null ? 0 : visible.getEdgeCount());
        return descriptor;
    }

    private List<String> currentSelectedNodeIds() {
        if (citationLockedNode != null) {
            return List.of(String.valueOf(citationLockedNode.getId()));
        }
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        VisualizationModel model = controller == null || activeWorkspace == null ? null : controller.getModel(activeWorkspace);
        List<String> ids = new ArrayList<>();
        if (model != null && model.getSelectedNodes() != null) {
            for (Node node : model.getSelectedNodes()) {
                ids.add(String.valueOf(node.getId()));
            }
        }
        ids.sort(String::compareTo);
        return ids;
    }

    private Map<String, Object> currentVisualizationConfiguration() {
        VisualizationController controller = Lookup.getDefault().lookup(VisualizationController.class);
        VisualizationModel model = controller == null || activeWorkspace == null ? null : controller.getModel(activeWorkspace);
        if (model == null) {
            return Map.of();
        }
        Map<String, Object> configuration = new LinkedHashMap<>();
        configuration.put("background_rgba", rgba(model.getBackgroundColor()));
        configuration.put("node_scale", model.getNodeScale());
        configuration.put("show_edges", model.isShowEdges());
        configuration.put("edge_color_mode", String.valueOf(model.getEdgeColorMode()));
        configuration.put("edge_scale", model.getEdgeScale());
        configuration.put("use_edge_weight", model.isUseEdgeWeight());
        configuration.put("rescale_edge_weight", model.isRescaleEdgeWeight());
        configuration.put("show_node_labels", model.isShowNodeLabels());
        configuration.put("node_label_color_mode", String.valueOf(model.getNodeLabelColorMode()));
        GraphModel labelGraphModel = currentGraphModel();
        if (labelGraphModel != null) {
            Integer labelRgba = null;
            boolean uniform = true;
            for (Node node : labelGraphModel.getGraph().getNodes()) {
                int color = node.getTextProperties().getColor().getRGB();
                if (labelRgba == null) {
                    labelRgba = color;
                } else if (labelRgba != color) {
                    uniform = false;
                }
            }
            if (uniform && labelRgba != null) {
                configuration.put("node_label_rgba", labelRgba);
            }
        }
        configuration.put("node_label_size_mode", String.valueOf(model.getNodeLabelSizeMode()));
        configuration.put("node_label_scale", model.getNodeLabelScale());
        Font nodeLabelFont = model.getNodeLabelFont();
        if (nodeLabelFont != null) {
            configuration.put("node_label_font_size", nodeLabelFont.getSize2D());
            configuration.put("node_label_font_bold", nodeLabelFont.isBold());
        }
        configuration.put("node_label_fit_to_node_size", model.isNodeLabelFitToNodeSize());
        configuration.put("show_edge_labels", model.isShowEdgeLabels());
        configuration.put("auto_select_neighbors", model.isAutoSelectNeighbors());
        configuration.put("cross_partition_focus", crossPartitionFocusEnabled);
        configuration.put("lighten_non_selected_auto", model.isLightenNonSelectedAuto());
        configuration.put("hide_non_selected_edges", model.isHideNonSelectedEdges());
        configuration.put("edge_selection_color", model.isEdgeSelectionColor());
        configuration.put("edge_in_selection_rgba", rgba(model.getEdgeInSelectionColor()));
        configuration.put("edge_out_selection_rgba", rgba(model.getEdgeOutSelectionColor()));
        configuration.put("edge_both_selection_rgba", rgba(model.getEdgeBothSelectionColor()));
        configuration.put("hide_non_selected_node_labels", model.isHideNonSelectedNodeLabels());
        configuration.put("priority_node_labels", priorityNodeLabelsEnabled);
        configuration.put("avoid_node_label_overlap", model.isAvoidNodeLabelOverlap());
        configuration.put("semantic_legend_enabled", semanticLegendEnabled);
        configuration.put("edge_label_color_mode", String.valueOf(model.getEdgeLabelColorMode()));
        configuration.put("edge_label_size_mode", String.valueOf(model.getEdgeLabelSizeMode()));
        configuration.put("edge_label_scale", model.getEdgeLabelScale());
        return configuration;
    }

    private Map<String, Object> appearanceFunctionDescriptor(
            Function function,
            String elementType
    ) {
        Map<String, Object> descriptor = new LinkedHashMap<>();
        descriptor.put("id", function.getId() == null ? "" : function.getId());
        descriptor.put("element_type", elementType);
        descriptor.put(
                "function_type",
                function.isRanking() ? "ranking"
                        : function.isPartition() ? "partition"
                        : function.isAttribute() ? "attribute" : "simple"
        );
        descriptor.put("valid", function.isValid());
        descriptor.put("has_changed", function.hasChanged());
        descriptor.put(
                "transformer_class",
                function.getTransformer() == null
                        ? ""
                        : function.getTransformer().getClass().getName()
        );
        if (function instanceof AttributeFunction attributeFunction) {
            Column column = attributeFunction.getColumn();
            if (column != null) {
                descriptor.put("attribute_id", column.getId());
                descriptor.put("attribute_title", column.getTitle());
            }
        }
        descriptor.put("transformer_properties", transformerProperties(function.getTransformer()));
        if (function instanceof PartitionFunction partitionFunction) {
            descriptor.put("partition_colors", partitionColors(partitionFunction));
        }
        Map<String, Object> inference = inferAppearanceFunctionApplied(function, elementType);
        descriptor.put("applied", inference.get("applied"));
        descriptor.put("applied_confidence", inference.get("confidence"));
        descriptor.put("applied_match_ratio", inference.get("match_ratio"));
        descriptor.put("applied_inference", inference.get("method"));
        return descriptor;
    }

    private Map<String, Object> transformerProperties(Object transformer) {
        if (transformer == null) {
            return Map.of();
        }
        Map<String, Object> properties = new LinkedHashMap<>();
        for (Method getter : transformer.getClass().getMethods()) {
            if (getter.getParameterCount() != 0
                    || getter.getName().equals("getClass")
                    || !(getter.getName().startsWith("get") || getter.getName().startsWith("is"))) {
                continue;
            }
            String stem = getter.getName().startsWith("get")
                    ? getter.getName().substring(3)
                    : getter.getName().substring(2);
            if (stem.isBlank()) {
                continue;
            }
            boolean writable = false;
            for (Method setter : transformer.getClass().getMethods()) {
                if (setter.getName().equals("set" + stem) && setter.getParameterCount() == 1) {
                    writable = true;
                    break;
                }
            }
            if (!writable) {
                continue;
            }
            try {
                Object value = bridgeSerializableValue(getter.invoke(transformer));
                if (value != null) {
                    String name = Character.toLowerCase(stem.charAt(0)) + stem.substring(1);
                    properties.put(name, value);
                }
            } catch (Throwable ignored) {
                // Unsupported transformer properties remain explicit omissions.
            }
        }
        return properties;
    }

    private Object bridgeSerializableValue(Object value) {
        if (value == null || value instanceof String || value instanceof Number || value instanceof Boolean) {
            return value;
        }
        if (value instanceof Color color) {
            return rgba(color);
        }
        if (value.getClass().isEnum()) {
            return String.valueOf(value);
        }
        if (value.getClass().isArray()) {
            List<Object> items = new ArrayList<>();
            for (int index = 0; index < Array.getLength(value); index++) {
                Object item = bridgeSerializableValue(Array.get(value, index));
                if (item != null) {
                    items.add(item);
                }
            }
            return items;
        }
        return null;
    }

    private Map<String, Object> partitionColors(PartitionFunction function) {
        GraphModel graphModel = currentGraphModel();
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        var partition = function.getPartition();
        if (graph == null || partition == null) {
            return Map.of();
        }
        Map<String, Object> colors = new LinkedHashMap<>();
        for (Object value : partition.getValues(graph)) {
            Color color = partition.getColor(value);
            if (color != null) {
                colors.put(String.valueOf(value), rgba(color));
            }
        }
        return colors;
    }

    private Map<String, Object> inferAppearanceFunctionApplied(
            Function function,
            String elementType
    ) {
        GraphModel graphModel = currentGraphModel();
        Graph graph = graphModel == null ? null : graphModel.getGraph();
        if (graph == null) {
            return appearanceInference(false, 0.0, "graph_unavailable", "low");
        }
        int compared = 0;
        int matched = 0;
        try {
            if (function instanceof PartitionFunction partitionFunction) {
                var partition = partitionFunction.getPartition();
                if (partition == null) {
                    return appearanceInference(
                            false,
                            0.0,
                            "partition_unavailable",
                            "low"
                    );
                }
                List<? extends org.gephi.graph.api.Element> elements = graphElementsSnapshot(
                        graph,
                        elementType,
                        250
                );
                for (org.gephi.graph.api.Element element : elements) {
                    Object value = partition.getValue(element, graph);
                    Color expected = partition.getColor(value);
                    if (expected != null) {
                        compared++;
                        if (colorDistance(expected.getRGB(), element.getRGBA()) <= 8.0) {
                            matched++;
                        }
                    }
                }
                double ratio = compared == 0 ? 0.0 : (double) matched / compared;
                return appearanceInference(
                        compared >= 2 && ratio >= 0.80,
                        ratio,
                        "partition_color_state_match",
                        compared >= 5 ? "high" : "medium"
                );
            }
            if (function instanceof RankingFunction rankingFunction) {
                Object transformer = function.getTransformer();
                Method minSize = findNoArgMethod(transformer, "getMinSize");
                Method maxSize = findNoArgMethod(transformer, "getMaxSize");
                Method rgbaColors = findNoArgMethod(transformer, "getColorsAsRgba");
                Method positions = findNoArgMethod(transformer, "getColorPositions");
                List<? extends org.gephi.graph.api.Element> elements = graphElementsSnapshot(
                        graph,
                        elementType,
                        250
                );
                if (minSize != null && maxSize != null && "node".equals(elementType)) {
                    double minimum = ((Number) minSize.invoke(transformer)).doubleValue();
                    double maximum = ((Number) maxSize.invoke(transformer)).doubleValue();
                    double tolerance = Math.max(0.10, Math.abs(maximum - minimum) * 0.04);
                    for (org.gephi.graph.api.Element element : elements) {
                        if (!(element instanceof Node node)) {
                            continue;
                        }
                        double normalized = rankingFunction.getRanking().getNormalizedValue(element, graph);
                        double expected = minimum + (maximum - minimum) * normalized;
                        compared++;
                        if (Math.abs(node.size() - expected) <= tolerance) {
                            matched++;
                        }
                    }
                    double ratio = compared == 0 ? 0.0 : (double) matched / compared;
                    return appearanceInference(
                            compared >= 2 && ratio >= 0.80,
                            ratio,
                            "ranking_size_state_match",
                            compared >= 5 ? "high" : "medium"
                    );
                }
                if (rgbaColors != null && positions != null) {
                    int[] colors = (int[]) rgbaColors.invoke(transformer);
                    float[] colorPositions = (float[]) positions.invoke(transformer);
                    for (org.gephi.graph.api.Element element : elements) {
                        float normalized = rankingFunction.getRanking().getNormalizedValue(element, graph);
                        int expected = interpolateColor(colors, colorPositions, normalized);
                        compared++;
                        if (colorDistance(expected, element.getRGBA()) <= 12.0) {
                            matched++;
                        }
                    }
                    double ratio = compared == 0 ? 0.0 : (double) matched / compared;
                    return appearanceInference(
                            compared >= 2 && ratio >= 0.80,
                            ratio,
                            "ranking_color_state_match",
                            compared >= 5 ? "high" : "medium"
                    );
                }
            }
        } catch (Throwable ignored) {
            return appearanceInference(false, 0.0, "state_match_failed", "low");
        }
        return appearanceInference(false, 0.0, "unsupported_transformer", "low");
    }

    private List<? extends org.gephi.graph.api.Element> graphElementsSnapshot(
            Graph graph,
            String elementType,
            int limit
    ) {
        org.gephi.graph.api.Element[] elements = "node".equals(elementType)
                ? graph.getNodes().toArray() : graph.getEdges().toArray();
        int count = Math.min(elements.length, limit);
        List<org.gephi.graph.api.Element> snapshot = new ArrayList<>(count);
        for (int index = 0; index < count; index++) {
            snapshot.add(elements[index]);
        }
        return snapshot;
    }

    private Map<String, Object> appearanceInference(
            boolean applied,
            double matchRatio,
            String method,
            String confidence
    ) {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("applied", applied);
        result.put("match_ratio", Math.round(matchRatio * 1000.0) / 1000.0);
        result.put("method", method);
        result.put("confidence", applied ? confidence : "low");
        return result;
    }

    private Method findNoArgMethod(Object target, String name) {
        if (target == null) {
            return null;
        }
        try {
            return target.getClass().getMethod(name);
        } catch (NoSuchMethodException ignored) {
            return null;
        }
    }

    private int interpolateColor(int[] colors, float[] positions, float value) {
        if (colors == null || colors.length == 0) {
            return 0;
        }
        if (colors.length == 1 || positions == null || positions.length != colors.length) {
            return colors[0];
        }
        int upper = 1;
        while (upper < positions.length && value > positions[upper]) {
            upper++;
        }
        if (upper >= positions.length) {
            return colors[colors.length - 1];
        }
        int lower = Math.max(0, upper - 1);
        float span = Math.max(0.00001f, positions[upper] - positions[lower]);
        float ratio = Math.max(0f, Math.min(1f, (value - positions[lower]) / span));
        Color start = new Color(colors[lower], true);
        Color end = new Color(colors[upper], true);
        int red = Math.round(start.getRed() + (end.getRed() - start.getRed()) * ratio);
        int green = Math.round(start.getGreen() + (end.getGreen() - start.getGreen()) * ratio);
        int blue = Math.round(start.getBlue() + (end.getBlue() - start.getBlue()) * ratio);
        int alpha = Math.round(start.getAlpha() + (end.getAlpha() - start.getAlpha()) * ratio);
        return new Color(red, green, blue, alpha).getRGB();
    }

    private double colorDistance(int leftRgba, int rightRgba) {
        Color left = new Color(leftRgba, true);
        Color right = new Color(rightRgba, true);
        double red = left.getRed() - right.getRed();
        double green = left.getGreen() - right.getGreen();
        double blue = left.getBlue() - right.getBlue();
        return Math.sqrt(red * red + green * green + blue * blue);
    }

    private Map<String, Object> currentAppearanceConfiguration() {
        AppearanceController controller = Lookup.getDefault().lookup(AppearanceController.class);
        AppearanceModel model = controller == null || activeWorkspace == null ? null : controller.getModel(activeWorkspace);
        if (model == null) {
            return Map.of();
        }
        List<Map<String, Object>> nodeFunctions = new ArrayList<>();
        for (Function function : model.getNodeFunctions()) {
            if (function.isAttribute() && function.isValid()) {
                nodeFunctions.add(appearanceFunctionDescriptor(function, "node"));
            }
        }
        List<Map<String, Object>> edgeFunctions = new ArrayList<>();
        for (Function function : model.getEdgeFunctions()) {
            if (function.isAttribute() && function.isValid()) {
                edgeFunctions.add(appearanceFunctionDescriptor(function, "edge"));
            }
        }
        Map<String, Object> configuration = new LinkedHashMap<>();
        configuration.put("node_functions", nodeFunctions);
        configuration.put("edge_functions", edgeFunctions);
        configuration.put("ranking_local_scale", model.isRankingLocalScale());
        configuration.put("partition_local_scale", model.isPartitionLocalScale());
        configuration.put("transform_null_values", model.isTransformNullValues());
        return configuration;
    }

    private Map<String, Object> elementAttributes(org.gephi.graph.api.Element element) {
        Map<String, Object> attributes = new LinkedHashMap<>();
        for (Column column : element.getAttributeColumns()) {
            Object value = element.getAttribute(column);
            if (value == null) {
                continue;
            }
            attributes.put(
                    column.getTitle() == null || column.getTitle().isBlank() ? column.getId() : column.getTitle(),
                    value instanceof Number || value instanceof Boolean ? value : String.valueOf(value)
            );
        }
        return attributes;
    }

    private Map<String, Object> nodeRecord(Graph graph, Node node) {
        Map<String, Object> record = new LinkedHashMap<>();
        record.put("id", String.valueOf(node.getId()));
        record.put("label", node.getLabel() == null ? "" : node.getLabel());
        record.put("x", node.x());
        record.put("y", node.y());
        record.put("z", node.z());
        record.put("size", node.size());
        record.put("color_rgba", rgba(node.getColor()));
        record.put("fixed", node.isFixed());
        record.put("degree", graph.getDegree(node));
        record.put("attributes", elementAttributes(node));
        return record;
    }

    private Map<String, Object> edgeRecord(Edge edge) {
        Map<String, Object> record = new LinkedHashMap<>();
        record.put("id", String.valueOf(edge.getId()));
        record.put("source", String.valueOf(edge.getSource().getId()));
        record.put("target", String.valueOf(edge.getTarget().getId()));
        record.put("label", edge.getLabel() == null ? "" : edge.getLabel());
        record.put("weight", edge.getWeight());
        record.put("directed", edge.isDirected());
        record.put("color_rgba", rgba(edge.getColor()));
        record.put("attributes", elementAttributes(edge));
        return record;
    }

    private Map<String, Object> workspaceSnapshot(GraphModel graphModel, Graph graph) {
        List<Map<String, Object>> nodes = new ArrayList<>();
        List<Map<String, Object>> edges = new ArrayList<>();
        for (Node node : graph.getNodes()) {
            nodes.add(nodeRecord(graph, node));
        }
        for (Edge edge : graph.getEdges()) {
            edges.add(edgeRecord(edge));
        }
        Graph visible = graphModel.getGraphVisible();
        List<String> visibleNodeIds = new ArrayList<>();
        List<String> visibleEdgeIds = new ArrayList<>();
        if (visible != null) {
            for (Node node : visible.getNodes()) {
                visibleNodeIds.add(String.valueOf(node.getId()));
            }
            for (Edge edge : visible.getEdges()) {
                visibleEdgeIds.add(String.valueOf(edge.getId()));
            }
        }
        Map<String, Object> snapshot = new LinkedHashMap<>();
        snapshot.put("captured_at", LocalDateTime.now().format(TIME_FORMAT));
        snapshot.put("capture_level", "app_state_snapshot");
        snapshot.put("workspace", workspaceName(activeWorkspace));
        snapshot.put("active_layout", selectedLayout);
        snapshot.put("layout_configuration", currentLayoutConfiguration());
        snapshot.put("layout_schema", availableLayoutSchema());
        snapshot.put("visualization_configuration", currentVisualizationConfiguration());
        snapshot.put("appearance_configuration", currentAppearanceConfiguration());
        snapshot.put("active_filter", currentFilterDescriptor(graphModel));
        snapshot.put("selected_node_ids", currentSelectedNodeIds());
        snapshot.put("selection_context", Map.of(
                "kind", citationLockedNode == null ? "native" : "clicked_node",
                "focus_node_id", citationLockedNode == null ? "" : String.valueOf(citationLockedNode.getId())
        ));
        snapshot.put("node_count", nodes.size());
        snapshot.put("edge_count", edges.size());
        snapshot.put("nodes", nodes);
        snapshot.put("edges", edges);
        snapshot.put("visible_node_ids", visibleNodeIds);
        snapshot.put("visible_edge_ids", visibleEdgeIds);
        snapshot.put("capture_boundary", "Unsaved graph state sampled by the Gephi bridge; mouse trajectories and transient intermediate selections are not captured.");
        return snapshot;
    }

    private synchronized void writeWorkspaceSnapshotSafely() {
        try {
            if (writer == null || activeWorkspace == null) {
                return;
            }
            GraphController controller = Lookup.getDefault().lookup(GraphController.class);
            GraphModel model = controller == null ? null : controller.getGraphModel(activeWorkspace);
            Graph graph = model == null ? null : model.getGraph();
            if (graph != null) {
                writer.snapshot(workspaceSnapshot(model, graph));
            }
        } catch (Throwable error) {
            if (writer != null) {
                writer.event("bridge_error", Map.of("message", "Workspace snapshot failed: " + error));
            }
        }
    }

    private static String workspaceName(Workspace workspace) {
        return workspace == null ? "" : workspace.getName();
    }

    private static String layoutName(Layout layout) {
        if (layout == null || layout.getBuilder() == null) {
            return "";
        }
        return layout.getBuilder().getName();
    }

    private static final class NodeState {
        final String label;
        final float x;
        final float y;
        final float z;
        final float size;
        final int rgba;

        private NodeState(String label, float x, float y, float z, float size, int rgba) {
            this.label = label;
            this.x = x;
            this.y = y;
            this.z = z;
            this.size = size;
            this.rgba = rgba;
        }

        static NodeState from(Node node) {
            return new NodeState(node.getLabel(), node.x(), node.y(), node.z(), node.size(), rgba(node.getColor()));
        }

        boolean positionChanged(NodeState previous) {
            return different(x, previous.x) || different(y, previous.y) || different(z, previous.z);
        }

        boolean appearanceChanged(NodeState previous) {
            return different(size, previous.size) || rgba != previous.rgba;
        }
    }

    private static final class EdgeState {
        final String label;
        final int rgba;

        private EdgeState(String label, int rgba) {
            this.label = label;
            this.rgba = rgba;
        }

        static EdgeState from(Edge edge) {
            return new EdgeState(edge.getLabel(), rgba(edge.getColor()));
        }

        boolean appearanceChanged(EdgeState previous) {
            return rgba != previous.rgba;
        }
    }

    private static boolean different(float a, float b) {
        return Math.abs(a - b) > 0.01f;
    }

    private static int rgba(Color color) {
        return color == null ? 0 : color.getRGB();
    }

    private static final class BridgeWriter {
        private final Path path;
        private final Path snapshotPath;
        private final Path heartbeatPath;
        private BufferedWriter writer;

        BridgeWriter(Path path) {
            this.path = path;
            this.snapshotPath = path.resolveSibling("workspace-snapshot.json");
            this.heartbeatPath = path.resolveSibling("bridge-heartbeat.json");
            try {
                Files.createDirectories(path.getParent());
                writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8);
            } catch (IOException error) {
                writer = null;
            }
        }

        synchronized void event(String type, Map<String, ?> payload) {
            if (writer == null) {
                return;
            }
            Map<String, Object> event = new LinkedHashMap<>();
            event.put("time", LocalDateTime.now().format(TIME_FORMAT));
            event.put("type", type);
            event.put("capture_level", "app_event");
            event.putAll(payload);
            try {
                writer.write(toJson(event));
                writer.newLine();
                writer.flush();
            } catch (IOException ignored) {
            }
        }

        synchronized void snapshot(Map<String, Object> snapshot) {
            try {
                Files.createDirectories(snapshotPath.getParent());
                Path temporary = snapshotPath.resolveSibling(snapshotPath.getFileName() + ".tmp");
                Files.writeString(temporary, toJson(snapshot), StandardCharsets.UTF_8);
                try {
                    Files.move(temporary, snapshotPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException error) {
                    Files.move(temporary, snapshotPath, StandardCopyOption.REPLACE_EXISTING);
                }
            } catch (IOException ignored) {
            }
        }

        synchronized void heartbeat(String workspace) {
            Map<String, Object> payload = new LinkedHashMap<>();
            payload.put("time", LocalDateTime.now().format(TIME_FORMAT));
            payload.put("workspace", workspace == null ? "" : workspace);
            payload.put("status", "running");
            try {
                Files.createDirectories(heartbeatPath.getParent());
                Path temporary = heartbeatPath.resolveSibling(heartbeatPath.getFileName() + ".tmp");
                Files.writeString(temporary, toJson(payload), StandardCharsets.UTF_8);
                try {
                    Files.move(temporary, heartbeatPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException error) {
                    Files.move(temporary, heartbeatPath, StandardCopyOption.REPLACE_EXISTING);
                }
            } catch (IOException ignored) {
            }
        }

        synchronized void close() {
            if (writer != null) {
                try {
                    writer.close();
                } catch (IOException ignored) {
                }
            }
        }

        private static String toJson(Map<String, Object> values) {
            StringBuilder builder = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<String, Object> entry : values.entrySet()) {
                if (!first) {
                    builder.append(',');
                }
                first = false;
                builder.append('"').append(escape(entry.getKey())).append('"').append(':');
                appendJsonValue(builder, entry.getValue());
            }
            builder.append('}');
            return builder.toString();
        }

        @SuppressWarnings("unchecked")
        private static void appendJsonValue(StringBuilder builder, Object value) {
            if (value == null) {
                builder.append("null");
            } else if (value instanceof Number || value instanceof Boolean) {
                builder.append(value);
            } else if (value instanceof Map<?, ?> map) {
                builder.append('{');
                boolean first = true;
                for (Map.Entry<?, ?> entry : map.entrySet()) {
                    if (!first) {
                        builder.append(',');
                    }
                    first = false;
                    builder.append('"').append(escape(String.valueOf(entry.getKey()))).append('"').append(':');
                    appendJsonValue(builder, entry.getValue());
                }
                builder.append('}');
            } else if (value instanceof Iterable<?> iterable) {
                builder.append('[');
                boolean first = true;
                for (Object item : iterable) {
                    if (!first) {
                        builder.append(',');
                    }
                    first = false;
                    appendJsonValue(builder, item);
                }
                builder.append(']');
            } else {
                builder.append('"').append(escape(String.valueOf(value))).append('"');
            }
        }

        private static String escape(String value) {
            return value
                    .replace("\\", "\\\\")
                    .replace("\"", "\\\"")
                    .replace("\n", "\\n")
                    .replace("\r", "\\r");
        }
    }
}
