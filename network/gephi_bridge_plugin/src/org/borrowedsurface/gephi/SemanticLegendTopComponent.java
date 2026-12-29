package org.borrowedsurface.gephi;

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.util.LinkedHashMap;
import java.util.Map;
import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.SwingUtilities;
import org.gephi.graph.api.Graph;
import org.gephi.graph.api.Node;
import org.gephi.graph.api.Column;
import org.openide.windows.Mode;
import org.openide.windows.TopComponent;
import org.openide.windows.WindowManager;

public final class SemanticLegendTopComponent extends TopComponent {
    private static SemanticLegendTopComponent instance;

    private static final Map<String, Color> DOMAINS = orderedColors(
            "Health Sciences", "#B2182B",
            "Life Sciences", "#007A3D",
            "Physical Sciences", "#0057A6",
            "Social Sciences", "#7A3E9D"
    );
    private static final Map<String, Color> CPC_SECTIONS = orderedColors(
            "A  Human necessities", "#E6A700",
            "B  Operations; transport", "#00A6D2",
            "C  Chemistry; metallurgy", "#D64F8B",
            "D  Textiles; paper", "#9A6324",
            "E  Fixed constructions", "#6B7280",
            "F  Mechanical engineering", "#8AAE22",
            "G  Physics", "#2D6CDF",
            "H  Electricity", "#F05A28",
            "Y  Emerging technologies", "#6C5CE7"
    );

    private SemanticLegendTopComponent() {
        setName("Semantic Legend");
        setDisplayName("Semantic Legend");
        setToolTipText("Science and technology visual encoding");
        setLayout(new BorderLayout());
        setPreferredSize(new Dimension(300, 560));
        JPanel content = new JPanel();
        content.setLayout(new BoxLayout(content, BoxLayout.Y_AXIS));
        content.setBorder(BorderFactory.createEmptyBorder(12, 14, 18, 14));
        content.setBackground(new Color(250, 250, 250));
        addHeading(content, "SCIENCE TOPICS - LEFT");
        DOMAINS.forEach((label, color) -> addColorRow(content, label, color));
        addSectionGap(content);
        addHeading(content, "EXACT CPC GROUPS - RIGHT");
        CPC_SECTIONS.forEach((label, color) -> addColorRow(content, label, color));
        addSectionGap(content);
        addHeading(content, "NODE SIZE");
        addSizeRow(content, "Relative weighted connectivity within each column");
        addSectionGap(content);
        addHeading(content, "CITATION EDGES");
        addEdgeRow(content, "Science citation", Color.decode("#1D6FA5"), 0.56f);
        addEdgeRow(content, "Paper-patent citation", Color.decode("#4B5563"), 0.72f);
        addEdgeRow(content, "Patent citation", Color.decode("#C65D16"), 0.52f);
        addSectionGap(content);
        addHeading(content, "FOCUS");
        JLabel focus = new JLabel(
                "<html>Hover: related links use a near-black stroke;<br>move away to restore the overview.</html>"
        );
        focus.setFont(focus.getFont().deriveFont(12.0f));
        focus.setAlignmentX(LEFT_ALIGNMENT);
        content.add(focus);
        content.add(Box.createVerticalGlue());
        JScrollPane scroll = new JScrollPane(content);
        scroll.setBorder(BorderFactory.createEmptyBorder());
        scroll.getVerticalScrollBar().setUnitIncrement(16);
        add(scroll, BorderLayout.CENTER);
    }

    public static boolean supports(Graph graph) {
        // Materialize before limiting the scan so Gephi's graph iterator releases its read lock.
        Node[] nodes = graph.getNodes().toArray();
        int limit = Math.min(nodes.length, 40);
        for (int index = 0; index < limit; index++) {
            Node node = nodes[index];
            Object nodeType = null;
            try {
                nodeType = node.getAttribute("node_type");
            } catch (IllegalArgumentException ignored) {
                for (Column column : node.getAttributeColumns()) {
                    if ("node_type".equals(column.getId())
                            || "node_type".equals(column.getTitle())) {
                        nodeType = node.getAttribute(column);
                        break;
                    }
                }
            }
            if ("science_topic".equals(String.valueOf(nodeType))
                    || "cpc_group".equals(String.valueOf(nodeType))
                    || "science_field".equals(String.valueOf(nodeType))
                    || "cpc_subclass".equals(String.valueOf(nodeType))) {
                return true;
            }
        }
        return false;
    }

    public static void showLegend() {
        SwingUtilities.invokeLater(() -> {
            if (instance == null) {
                instance = new SemanticLegendTopComponent();
            }
            WindowManager windowManager = WindowManager.getDefault();
            if (windowManager.findMode(instance) == null) {
                TopComponent context = windowManager.findTopComponent("ContextTopComponent");
                Mode mode = context == null ? null : windowManager.findMode(context);
                if (mode == null) {
                    mode = windowManager.findMode("properties");
                }
                if (mode != null && mode.canDock(instance)) {
                    mode.dockInto(instance);
                }
            }
            instance.open();
            instance.requestVisible();
        });
    }

    public static void hideLegend() {
        SwingUtilities.invokeLater(() -> {
            if (instance != null) {
                instance.close();
            }
        });
    }

    @Override
    public int getPersistenceType() {
        return PERSISTENCE_NEVER;
    }

    @Override
    protected String preferredID() {
        return "BorrowedSurfaceSemanticLegend";
    }

    private static Map<String, Color> orderedColors(String... values) {
        Map<String, Color> colors = new LinkedHashMap<>();
        for (int index = 0; index < values.length; index += 2) {
            colors.put(values[index], Color.decode(values[index + 1]));
        }
        return colors;
    }

    private static void addHeading(JPanel content, String value) {
        JLabel heading = new JLabel(value);
        heading.setFont(heading.getFont().deriveFont(Font.BOLD, 12.0f));
        heading.setAlignmentX(LEFT_ALIGNMENT);
        content.add(heading);
        content.add(Box.createVerticalStrut(5));
    }

    private static void addSectionGap(JPanel content) {
        content.add(Box.createVerticalStrut(14));
    }

    private static void addColorRow(JPanel content, String label, Color color) {
        JPanel row = rowPanel();
        JPanel swatch = new JPanel();
        swatch.setBackground(color);
        swatch.setPreferredSize(new Dimension(12, 12));
        swatch.setMinimumSize(new Dimension(12, 12));
        swatch.setMaximumSize(new Dimension(12, 12));
        row.add(swatch);
        row.add(Box.createHorizontalStrut(8));
        row.add(new JLabel(label));
        content.add(row);
        content.add(Box.createVerticalStrut(3));
    }

    private static void addEdgeRow(JPanel content, String label, Color color, float alpha) {
        JPanel row = rowPanel();
        row.add(new EdgeSample(color, alpha));
        row.add(Box.createHorizontalStrut(8));
        row.add(new JLabel(label + "  " + Math.round(alpha * 100) + "%"));
        content.add(row);
        content.add(Box.createVerticalStrut(3));
    }

    private static void addSizeRow(JPanel content, String label) {
        JPanel row = rowPanel();
        row.add(new SizeSample());
        row.add(Box.createHorizontalStrut(8));
        JLabel text = new JLabel("<html>" + label + "</html>");
        row.add(text);
        content.add(row);
    }

    private static JPanel rowPanel() {
        JPanel row = new JPanel();
        row.setOpaque(false);
        row.setLayout(new BoxLayout(row, BoxLayout.X_AXIS));
        row.setAlignmentX(LEFT_ALIGNMENT);
        return row;
    }

    private static final class EdgeSample extends JComponent {
        private final Color color;
        private final float alpha;

        private EdgeSample(Color color, float alpha) {
            this.color = color;
            this.alpha = alpha;
            setPreferredSize(new Dimension(38, 14));
            setMinimumSize(new Dimension(38, 14));
            setMaximumSize(new Dimension(38, 14));
        }

        @Override
        protected void paintComponent(Graphics graphics) {
            Graphics2D canvas = (Graphics2D) graphics.create();
            canvas.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            canvas.setColor(new Color(color.getRed(), color.getGreen(), color.getBlue(), Math.round(alpha * 255)));
            canvas.fillRect(0, 6, getWidth(), 3);
            canvas.dispose();
        }
    }

    private static final class SizeSample extends JComponent {
        private SizeSample() {
            setPreferredSize(new Dimension(38, 24));
            setMinimumSize(new Dimension(38, 24));
            setMaximumSize(new Dimension(38, 24));
        }

        @Override
        protected void paintComponent(Graphics graphics) {
            Graphics2D canvas = (Graphics2D) graphics.create();
            canvas.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            canvas.setColor(new Color(95, 99, 104));
            canvas.fillOval(1, 10, 8, 8);
            canvas.fillOval(17, 2, 20, 20);
            canvas.dispose();
        }
    }
}
