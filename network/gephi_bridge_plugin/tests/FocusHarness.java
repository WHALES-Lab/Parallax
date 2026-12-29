import java.lang.reflect.*;
import java.util.*;
import java.awt.Font;
import java.awt.Color;
import com.google.gson.JsonObject;
import org.gephi.graph.api.*;
import org.gephi.project.api.Workspace;
import org.gephi.visualization.api.*;
import org.openide.util.lookup.*;
import org.borrowedsurface.gephi.Installer;

public class FocusHarness {
 static GraphModel graphModel;
 static VisualizationModel model;
 static Column[] columns;
 static boolean rectangle;
 static boolean custom;
 static boolean edgeSelectionColor = true;
 static float edgeScale = 1f;
 static LabelColorMode labelColorMode;
 static Font labelFont = new Font("SansSerif", Font.BOLD, 32);
 static float[] framed;
 static Collection<Node> selected = List.of();
 @SuppressWarnings("unchecked") static <T> T proxy(Class<T> type, InvocationHandler handler) {
  return (T)Proxy.newProxyInstance(type.getClassLoader(), new Class[]{type}, handler);
 }
 static Object defaultValue(Method method) {
  Class<?> type = method.getReturnType();
  if(type == boolean.class) return false;
  if(type == float.class) return 1f;
  if(type == double.class) return 1d;
  if(type == int.class) return 0;
  return null;
 }
 public static class TestLookup extends ProxyLookup {
  public TestLookup() { super(Lookups.fixed(
   proxy(GraphController.class, (p,m,a) -> m.getName().equals("getGraphModel") ? graphModel : defaultValue(m)),
   proxy(VisualizationController.class, (p,m,a) -> {
    if(m.getName().equals("getModel")) return model;
    if(m.getName().equals("setNodeLabelColumns")) columns = (Column[])a[0];
    if(m.getName().equals("selectNodes")) {selected = Arrays.asList((Node[])a[0]); custom = true;}
    if(m.getName().equals("setDirectMouseSelection")) {custom = false; rectangle = false;}
    if(m.getName().equals("setEdgeSelectionColor")) edgeSelectionColor = (boolean)a[0];
    if(m.getName().equals("setEdgeScale")) edgeScale = (float)a[0];
    if(m.getName().equals("setNodeLabelColorMode")) labelColorMode = (LabelColorMode)a[0];
    if(m.getName().equals("setNodeLabelFont")) labelFont = (Font)a[0];
    if(m.getName().equals("centerOn")) framed = new float[]{(float)a[0],(float)a[1],(float)a[2],(float)a[3]};
    return defaultValue(m);
   })
  )); }
 }
 static void check(boolean ok, String message) {if(!ok) throw new AssertionError(message);}
 public static void main(String[] args) throws Exception {
  System.setProperty("org.openide.util.Lookup", TestLookup.class.getName());
  graphModel = GraphModel.Factory.newInstance();
  Graph graph = graphModel.getGraph();
  Node a = graphModel.factory().newNode("science:A"), b = graphModel.factory().newNode("science:B"), c = graphModel.factory().newNode("science:C");
  a.setLabel("Original A"); b.setLabel("Original B"); c.setLabel("Original C");
  graph.addNode(a);graph.addNode(b);graph.addNode(c);
  graph.addEdge(graphModel.factory().newEdge(a,b));
  graph.addEdge(graphModel.factory().newEdge(a,a));
  a.setColor(new Color(0x99c1b9));b.setColor(new Color(0xd88c9a));c.setColor(new Color(0x8e7dbe));
  for (Edge edge : graph.getEdges()) edge.setColor(new Color(0x64a6bd));
  Column hover = graphModel.getNodeTable().addColumn("hover_label", String.class);
  a.setAttribute(hover,"Original A | full attributes");b.setAttribute(hover,"Original B | full attributes");
  columns = new Column[]{hover};
  a.setX(0);b.setX(200);c.setX(400);
  model = proxy(VisualizationModel.class, (p,m,v) -> {
   switch(m.getName()) {
    case "isRectangleSelection": return rectangle;
    case "isCustomSelection": return custom;
    case "getSelectedNodes": return selected;
    case "getNodeLabelColumns": return columns;
    case "getNodeLabelFont": return labelFont;
    case "getNodeLabel": return String.valueOf(((Node)v[0]).getAttribute(columns[0]));
    default: return defaultValue(m);
   }
  });
  Installer installer = new Installer();
  Field active = Installer.class.getDeclaredField("activeWorkspace");active.setAccessible(true);active.set(installer,proxy(Workspace.class,(p,m,v)->m.getName().equals("getName") ? "Test workspace" : defaultValue(m)));
  Method appearance = Installer.class.getDeclaredMethod("applyVisualizationConfiguration",JsonObject.class,List.class,List.class);appearance.setAccessible(true);
  JsonObject descriptor = new JsonObject();
  descriptor.addProperty("node_label_color_mode","SELF");
  descriptor.addProperty("node_label_rgba",new Color(66,66,66).getRGB());
  descriptor.addProperty("edge_selection_color",false);
  descriptor.addProperty("node_label_font_size",16);
  descriptor.addProperty("node_label_font_bold",false);
  appearance.invoke(installer,descriptor,new ArrayList<String>(),new ArrayList<String>());
  check(!edgeSelectionColor && labelColorMode == LabelColorMode.SELF,"selection must use original edge colors and independent label colors");
  check(!labelFont.isBold() && labelFont.getSize()==16,"false bold must clear old bold style");
  Method fontPolicy=Installer.class.getDeclaredMethod("citationInteractionFont",Font.class);fontPolicy.setAccessible(true);
  Font interactionFont=(Font)fontPolicy.invoke(installer,new Font("SansSerif",Font.BOLD,32));
  check(interactionFont.getSize()==16 && !interactionFont.isBold(),"interaction font must not inherit oversized bold labels");
  for (Node node : graph.getNodes()) check(node.getTextProperties().getColor().equals(new Color(66,66,66)),"node label text must use #424242");
  Field focus = Installer.class.getDeclaredField("citationLockedNode");focus.setAccessible(true);focus.set(installer,a);
  Method nativeGroup = Installer.class.getDeclaredMethod("isNativeCitationGroupSelection",VisualizationModel.class,Collection.class);nativeGroup.setAccessible(true);
  check(!(boolean)nativeGroup.invoke(installer,model,List.of(a,b)),"automatic neighbors must preserve clicked focus");
  Method neighborhood = Installer.class.getDeclaredMethod("citationLockedNeighborhood",Graph.class,Node.class);neighborhood.setAccessible(true);
  Node[] highlighted = (Node[])neighborhood.invoke(installer,graph,a);
  check(highlighted.length == 2,"self-loop must not duplicate the focus in its neighborhood");
  VisualizationController controller = org.openide.util.Lookup.getDefault().lookup(VisualizationController.class);
  Method presentation=Installer.class.getDeclaredMethod("refreshCitationLockedPresentation",VisualizationController.class,Graph.class,Node.class);presentation.setAccessible(true);
  presentation.invoke(installer,controller,graph,a);
  check(!edgeSelectionColor && edgeScale == 1f,"click must not enable dark edge overrides or thicken edges");
  controller.setDirectMouseSelection();
  controller.selectNodes(highlighted);
  check(model.isCustomSelection(),"selectNodes must reproduce Gephi's CUSTOM mode transition");
  check(!(boolean)nativeGroup.invoke(installer,model,selected),"bridge-generated CUSTOM neighbors must preserve focus");
  Class<?> writerClass = Class.forName("org.borrowedsurface.gephi.Installer$BridgeWriter");
  Constructor<?> writerConstructor = writerClass.getDeclaredConstructor(java.nio.file.Path.class);writerConstructor.setAccessible(true);
  Object eventWriter = writerConstructor.newInstance(java.nio.file.Path.of(args[0],"focus-events.jsonl"));
  Field writerField = Installer.class.getDeclaredField("writer");writerField.setAccessible(true);writerField.set(installer,eventWriter);
  Method sample = Installer.class.getDeclaredMethod("sampleSelection",Graph.class,GraphModel.class);sample.setAccessible(true);
  sample.invoke(installer,graph,graphModel);
  check(focus.get(installer) == a,"selection sampling must not unlock a programmatically highlighted click");
  Method selectedIds = Installer.class.getDeclaredMethod("currentSelectedNodeIds");selectedIds.setAccessible(true);
  check(selectedIds.invoke(installer).equals(List.of("science:A")),"snapshot selection must contain only the clicked node");
  String emitted = java.nio.file.Files.readString(java.nio.file.Path.of(args[0],"focus-events.jsonl"));
  check(emitted.contains("\"selection_origin\":\"click_focus\""),"sample event must identify click origin");
  check(!emitted.contains("citation_focus_unlocked"),"sample must not emit a false unlock");
  check(!(boolean)nativeGroup.invoke(installer,model,List.of(a,a,b)),"duplicate focus IDs must not turn click into brush");
  Method neighborCount = Installer.class.getDeclaredMethod("citationNeighborCount",Graph.class,Node.class);neighborCount.setAccessible(true);
  check((int)neighborCount.invoke(installer,graph,a) == 1,"neighbor count must exclude the self-loop");
  check((boolean)nativeGroup.invoke(installer,model,List.of(c)),"custom selection of a different single node must release old focus");
  check((boolean)nativeGroup.invoke(installer,model,List.of(b,c)),"changed selection must replace clicked focus");
  rectangle=true;
  check((boolean)nativeGroup.invoke(installer,model,List.of(a,b)),"rectangle must replace focus even with identical node IDs");
  rectangle=false;
  focus.set(installer,null);
  check((boolean)nativeGroup.invoke(installer,model,List.of(a,b)),"custom group without click evidence must remain a group");
  focus.set(installer,a);
  Method labels=Installer.class.getDeclaredMethod("applyCitationLockedNonOverlappingLabels",VisualizationModel.class,Graph.class,Node.class,Node.class);labels.setAccessible(true);
  labels.invoke(installer,model,graph,a,null);
  check(columns[0].isProperty(),"ID column must be a native graph property");
  check("science:A".equals(model.getNodeLabel(a,graph.getView())),"locked label must display ID");
  labels.invoke(installer,model,graph,a,b);
  check("Original B | full attributes".equals(model.getNodeLabel(b,graph.getView())),"hover must retain full attributes");
  check(b.getTextProperties().isVisible() && !a.getTextProperties().isVisible(),"hover must expand only one label");
  labels.invoke(installer,model,graph,a,null);
  check("science:A".equals(model.getNodeLabel(a,graph.getView())),"pointer exit must restore IDs");
  a.getTextProperties().setSize(100f);
  labels.invoke(installer,model,graph,a,null);
  Method boundsMethod=Installer.class.getDeclaredMethod("citationLabelBounds",VisualizationModel.class,Graph.class,Node.class);boundsMethod.setAccessible(true);
  java.awt.geom.Rectangle2D bounds=(java.awt.geom.Rectangle2D)boundsMethod.invoke(installer,model,graph,a);
  Method frame=Installer.class.getDeclaredMethod("frameCitationLockedNeighborhood",VisualizationController.class,VisualizationModel.class,Graph.class,Node.class);frame.setAccessible(true);
  frame.invoke(installer,controller,model,graph,a);
  check(framed[0]-framed[2]/2 <= bounds.getMinX() && framed[0]+framed[2]/2 >= bounds.getMaxX(),"camera must include the complete visible label, not only node centers");
  a.getTextProperties().setSize(1f);
  check("Original A".equals(a.getLabel()) && "Original B | full attributes".equals(b.getAttribute(hover)),"data must remain unchanged");
  rectangle=true;custom=false;selected=List.of(a,b);
  sample.invoke(installer,graph,graphModel);
  check(focus.get(installer)==null && !edgeSelectionColor,"brushing must release click without restoring dark edges");
  check(a.getColor().equals(new Color(0x99c1b9)) && b.getColor().equals(new Color(0xd88c9a)),"click, hover and brush must retain node palette");
  for (Edge edge : graph.getEdges()) check(edge.getColor().equals(new Color(0x64a6bd)),"click and brush must retain edge colors");
  for (Node node : graph.getNodes()) check(node.getTextProperties().getColor().equals(new Color(66,66,66)),"hover and brush must retain ink labels");
  Method closeWriter = writerClass.getDeclaredMethod("close");closeWriter.setAccessible(true);closeWriter.invoke(eventWriter);
  System.out.println("PASS: click/brush distinction, retained node/edge palette and width, #424242 labels, full hover details, unchanged raw attributes");
 }
}
