const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ImageRun,
  Header, Footer, AlignmentType, HeadingLevel,
  PageNumber, PageBreak, BorderStyle, Table,
  TableRow, TableCell, WidthType, ShadingType,
  VerticalAlign
} = require('docx');

const root = __dirname;
const output = path.join(root, '项目书_2.3_刘锦潼_局部避障与路径重规划.docx');
const CONTENT_WIDTH = 9026;
const border = { style: BorderStyle.SINGLE, size: 4, color: 'D5DBDB' };
const borders = { top: border, bottom: border, left: border, right: border };

function run(text, options = {}) {
  return new TextRun({ text, font: options.font || 'SimSun', size: options.size || 21, color: options.color || '222222', ...options });
}
function body(text, options = {}) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: 270, after: 90 },
    firstLineIndent: 420,
    children: [run(text, options)],
  });
}
function compact(text, options = {}) {
  return new Paragraph({
    alignment: options.alignment || AlignmentType.LEFT,
    spacing: { line: options.line || 250, before: options.before || 0, after: options.after || 80 },
    children: [run(text, options)],
  });
}
function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    alignment: AlignmentType.CENTER,
    keepNext: true,
    spacing: { before: 80, after: 140 },
    children: [run(text, { font: 'SimHei', size: 27, bold: true, color: '1F4E79' })],
  });
}
function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    alignment: AlignmentType.LEFT,
    keepNext: true,
    spacing: { before: 100, after: 80 },
    children: [run(text, { font: 'SimHei', size: 23, bold: true, color: '1F4E79' })],
  });
}
function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    alignment: AlignmentType.LEFT,
    keepNext: true,
    spacing: { before: 70, after: 55 },
    children: [run(text, { font: 'SimHei', size: 21, bold: true, color: '34495E' })],
  });
}
function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}
function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    keepNext: true,
    spacing: { before: 30, after: 80 },
    children: [run(text, { font: 'SimSun', size: 18, bold: true, color: '444444' })],
  });
}
function figure(file, width, height, alt) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    keepNext: true,
    spacing: { before: 40, after: 20 },
    children: [new ImageRun({
      type: 'png',
      data: fs.readFileSync(path.join(root, file)),
      transformation: { width, height },
      altText: { title: alt, description: alt, name: file },
    })],
  });
}
function formula(parts) {
  const children = [];
  for (const part of parts) {
    if (typeof part === 'string') children.push(run(part, { font: 'Cambria Math', size: 22, italics: true }));
    else if (part.sub) children.push(run(part.sub, { font: 'Cambria Math', size: 16, italics: true, subScript: true }));
    else if (part.sup) children.push(run(part.sup, { font: 'Cambria Math', size: 16, italics: true, superScript: true }));
  }
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 30, after: 90 },
    border: { top: { style: BorderStyle.SINGLE, size: 2, color: 'D5DBDB' }, bottom: { style: BorderStyle.SINGLE, size: 2, color: 'D5DBDB' } },
    children,
  });
}
function cell(text, width, header = false) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    borders,
    margins: { top: 70, bottom: 70, left: 110, right: 110 },
    shading: { fill: header ? 'EAF2F8' : 'FFFFFF', type: ShadingType.CLEAR },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      alignment: header ? AlignmentType.CENTER : AlignmentType.LEFT,
      spacing: { line: 230, after: 0 },
      children: [run(text, { font: header ? 'SimHei' : 'SimSun', size: header ? 19 : 18, bold: header, color: header ? '1F4E79' : '222222' })],
    })],
  });
}
function table(rows, widths) {
  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((row, index) => new TableRow({ children: row.map((text, col) => cell(text, widths[col], index === 0)) })),
  });
}

const pages = [];

// Page 1: problem and goals
pages.push([
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 80 },
    children: [run('2.3 项目研究方案——技术方向', { font: 'SimHei', size: 31, bold: true, color: '1F2D3D' })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 160 },
    children: [run('（3）局部避障与路径重规划', { font: 'SimHei', size: 26, bold: true, color: '1F618D' })],
  }),
  compact('所属作品：智协同控——空地一体大规模异构无人集群协同防控系统    技术对象：3 UAV + 3 CAV    仿真平台：PyBullet / gym-pybullet-drones', { alignment: AlignmentType.CENTER, size: 17, color: '5D6D7E', after: 130 }),
  h2('一、问题定义与技术目标'),
  body('空地异构无人集群执行灾害救援、关键区域快速围控和跨域巡检时，需要同时处理临近障碍和集群成员状态变化。静态障碍会改变当前可行运动方向，动态障碍和地面无人车会使局部环境持续变化；当某个节点临时失效时，原有的“无人机—目标”绑定也会被破坏。若剩余平台仍保持固定分工，故障节点对应的目标将无人接管，集群可能出现局部平台正常、整体任务却未完成的情况。'),
  body('本技术方向建立“任务级在线重规划 + 运动级局部避障”的双层协同机制。上层监视节点状态，在故障事件发生后重新组织活跃无人机和未完成目标，形成新的有序目标队列；下层依据当前状态、当前目标以及障碍物位置，连续计算短时安全运动指令。两层通过当前目标、位置、速度、到达状态和异常状态交换信息。'),
  body('研究目标是形成一个可重复运行、可解释、可扩展的技术闭环：在不依赖完整环境地图的条件下完成实时局部避障；在节点失效后快速更新任务分配并保持目标覆盖；在目标改变时不重置底层控制器，降低运动指令突变；同时为后续目标检测、态势感知和分布式协同决策模块预留统一接口。'),
  table([
    ['层次', '主要对象', '承担功能'],
    ['任务级', '节点状态、活跃 UAV、目标集合', '故障检测、代价计算、目标匹配、队列更新'],
    ['运动级', '位置、速度、障碍、CAV 状态', 'EAPF 合力计算、速度限幅、PID 控制与安全反馈'],
  ], [1500, 3000, 4526]),
]);

// Page 2: architecture
pages.push([
  h2('二、双层协同总体架构'),
  body('任务级重规划属于事件触发层，运动级避障属于周期执行层。正常运行时，上层保持每架 UAV 的目标队列，下层以队列头部目标为引力方向；发生节点故障时，上层将失效节点移出活跃集合，保留尚未完成的目标并更新队列，下层继续使用同一套障碍处理逻辑。'),
  body('上层输入包括活跃无人机集合、当前位置、节点健康状态和未完成目标。系统先以当前位置到目标的距离构造代价矩阵，完成一对一匹配；当活跃 UAV 少于目标数量时，再把未匹配目标追加到最近的活跃 UAV 队列中。输出不是单个目标，而是“活跃 UAV—有序目标队列”的映射。'),
  body('下层输入包括当前 UAV 的位置 p、速度 v、当前目标位置、静态障碍、动态障碍和其他 CAV 位置。EAPF 输出短时运动方向，经速度限幅后形成期望位置，再交给 DSLPIDControl 完成底层控制。上层只改变目标及其顺序，下层不因一次重规划而重置。'),
  figure('architecture.png', 580, 338, '局部避障与路径重规划双层协同架构'),
  caption('图1  局部避障与路径重规划双层协同架构'),
]);

// Page 3: EAPF
pages.push([
  h2('三、基于 EAPF 的实时局部避障'),
  h3('3.1 状态输入与滚动执行'),
  body('每个控制周期读取 UAV 的位置、速度和任务状态，同时更新动态障碍与 CAV 位置。系统把空中静态障碍、地面障碍、动态障碍和其他 CAV 统一转换为待回避对象。对每架未完成任务的 UAV，依次确定当前目标、计算合力、进行速度限幅、更新短时位置，并将结果交给 PID 控制器。'),
  body('局部避障采用“观测—计算—控制—再观测”的滚动方式，不预先生成一条固定完整路线。障碍位置、目标方向或集群状态变化时，下一控制周期的合力立即更新，因此能够处理动态障碍和上层目标切换。'),
  h3('3.2 合力构成与 Word 原生公式'),
  compact('EAPF 的期望运动方向由目标引力、障碍斥力、切向绕行力和地面约束四部分组成：', { size: 19, after: 50 }),
  formula(['v', { sub: 'des' }, ' = v', { sub: 'att' }, ' + v', { sub: 'rep' }, ' + v', { sub: 'tan' }, ' + v', { sub: 'ground' }]),
  body('目标引力推动无人机接近当前目标。设 p 为当前位置，p_g 为目标位置，ξ 为引力系数，则目标引力可写为：'),
  formula(['v', { sub: 'att' }, ' = ξ (p', { sub: 'g' }, ' − p)']),
  body('对第 i 个障碍物，e_i 表示无人机指向远离障碍的相对位置，r_i 为距离，Q* 为有效感知半径，η 为斥力系数，ρ(r_i) 为距离衰减因子。实现中对感知范围内的静态障碍、动态障碍和 CAV 斥力求和。'),
  formula(['v', { sub: 'rep,i' }, ' = η (1/r', { sub: 'i' }, ' − 1/Q*) · e', { sub: 'i' }, ' / r', { sub: 'i' }, { sup: '3' }, ' · ρ(r', { sub: 'i' }, ')']),
  body('经典人工势场在对称障碍前可能出现两侧斥力抵消。EAPF 根据目标方向与障碍相对方向选择水平正交方向，加入切向绕行力，使无人机主动沿障碍侧面通过，而不是在障碍正前方振荡。'),
  figure('eapf-principle.png', 580, 338, 'EAPF 引力、斥力、切向绕行力与地面约束示意'),
  caption('图2  EAPF 引力、斥力、切向绕行力与地面约束示意'),
]);

// Page 4: failure and re-planning
pages.push([
  h2('四、节点故障触发与在线路径重规划'),
  h3('4.1 故障事件与任务保留'),
  body('节点故障是上层重规划的触发事件。当前仿真通过可配置的故障时刻和故障节点索引提供可重复的失效接口；工程实现中，该接口可以替换为心跳超时、通信中断、位置异常或健康状态监测。故障发生后，系统将节点标记为失效并执行迫降，停止其正常任务控制。'),
  body('故障处理必须同时满足两个约束：失效节点不能继续参加任务分配，尚未完成的目标不能因为节点退出而被删除。若活跃 UAV 数量少于目标数量，输出必须允许一架 UAV 按顺序执行多个目标，因此重规划模块维护的是“活跃 UAV—目标队列”映射，而不是一次性的目标编号。'),
  h3('4.2 代价矩阵与匈牙利匹配'),
  body('设故障后的活跃无人机集合为 A，未完成目标集合为 G。当前实现以活跃 UAV 的水平位置与目标水平位置之间的欧氏距离作为基础代价，构造代价矩阵 C：'),
  formula(['C', { sub: 'ij' }, ' = || p', { sub: 'i,xy' }, ' − g', { sub: 'j,xy' }, ' ||', { sub: '2' }]),
  body('对 C 执行匈牙利算法，得到本轮一对一匹配，使每个活跃 UAV 至少获得一个目标，并避免仅凭最近邻贪心造成的明显冲突。当目标数量多于活跃 UAV 时，先识别未匹配目标，再按最近原则追加到活跃 UAV 队列，最后按距离由近到远排序。这里的准确表述是“一对一最优匹配 + 剩余目标追加”，不是对整个多目标序列做严格全局最优。'),
  figure('replan-flow.png', 560, 420, '节点故障后的在线重规划流程'),
  caption('图3  节点故障后的在线重规划流程'),
]);

// Page 5: queue and execution
pages.push([
  h2('五、目标队列执行与系统闭环'),
  h3('5.1 多目标队列与稳定切换'),
  body('每架活跃 UAV 维护一个目标队列和当前目标索引。执行过程中，队列头部目标被发送给 EAPF 作为引力方向；当水平距离进入到达阈值后，系统不立即切换，而是进入短时停留状态，使 PID 控制器有时间将 UAV 稳定在目标中心。停留计时结束后，若队列仍有目标则索引前移，否则将该 UAV 标记为完成。'),
  body('目标覆盖状态以“实际到达”作为依据，而不是以“已经分配”作为依据。这样可以区分已分配、正在执行、已到达和未完成四种状态，避免目标尚未完成却被提前计入任务覆盖。发生故障时，当前队列被暂停，重规划模块生成的新队列再交给同一个局部避障闭环。'),
  figure('queue-state.png', 580, 368, '目标队列状态机与控制闭环'),
  caption('图4  目标队列状态机与下层控制闭环'),
  h3('5.2 实现步骤'),
  compact('第一步，建立统一状态接口；第二步，初始化目标集合和目标队列；第三步，在控制周期内运行 EAPF 并由 PID 执行；第四步，监视故障、碰撞和到达状态；第五步，在故障事件后重建队列并继续执行，直至目标全部完成或输出未完成告警。', { size: 19, after: 60 }),
]);

// Page 6: interfaces, innovation and boundary
pages.push([
  h2('六、实现接口、技术创新与安全边界'),
  h3('6.1 模块接口与执行闭环'),
  body('模块接口分为状态输入、环境输入和任务输入三类。状态输入包括 UAV 位置、速度、健康状态和到达状态；环境输入包括静态障碍、动态障碍、CAV 位置及其更新时间；任务输入包括目标集合、目标优先级和当前任务模式。模块输出包括短时运动目标、队列变化事件、故障迫降状态、目标覆盖状态和安全告警。'),
  table([
    ['接口类别', '输入内容', '输出或作用'],
    ['状态接口', '位置、速度、健康、到达', '更新运行状态，触发异常处理'],
    ['环境接口', '静态/动态障碍、CAV 位置', '供 EAPF 计算局部回避方向'],
    ['任务接口', '目标集合、优先级、任务模式', '生成或更新 UAV 目标队列'],
  ], [1600, 3300, 4126]),
  h3('6.2 技术创新与适用边界'),
  compact('（1）在反应式人工势场中加入切向绕行力，使无人机在对称或狭窄障碍附近具备主动选择绕行方向的能力。', { size: 19, after: 45 }),
  compact('（2）将节点故障处理由“停止故障节点”扩展为“保留任务—重新匹配—队列执行”的闭环，使剩余平台能够接管未完成目标。', { size: 19, after: 45 }),
  compact('（3）将任务级重规划与运动级避障解耦，上层更新目标及顺序，下层继续使用统一的障碍处理规则，降低目标切换对控制稳定性的影响。', { size: 19, after: 45 }),
  compact('（4）当前代价矩阵使用当前位置到目标的平面距离，故障触发使用可重复的仿真接口；真实系统还可加入通信质量、剩余电量、载荷能力和时间窗等约束。', { size: 19, after: 55 }),
  h3('6.3 安全策略与后续扩展'),
  body('系统对水平、垂直控制量进行限幅，避免近障碍时斥力突然放大；对障碍物接触和低高度进行独立监测；故障节点进入迫降并退出任务分配；到达判定与坠毁判定解耦；目标切换前保留稳定停留时间。若目标无法重新分配，则输出任务未完成告警。'),
  body('当前方法属于任务级在线重规划与反应式局部避障，不能替代需要完整地图、复杂约束或严格最优性证明的全局规划器。后续可将能耗、风险、通信和任务优先级纳入代价函数，并把全局规划结果作为 EAPF 的参考目标。本文节只说明方法、流程和接口，量化结果与演示素材应放在项目书后续的实验验证和成果展示部分。'),
]);

const children = [];
for (let i = 0; i < pages.length; i += 1) {
  children.push(...pages[i]);
  if (i < pages.length - 1) children.push(pageBreak());
}

const doc = new Document({
  creator: 'Proma Agent',
  title: '2.3 项目研究方案——局部避障与路径重规划',
  description: '挑战杯项目书技术方向，刘锦潼负责部分，A4约6页Word版',
  styles: {
    default: {
      document: {
        run: { font: 'SimSun', size: 21, color: '222222' },
        paragraph: { spacing: { line: 270, after: 90 } },
      },
    },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: 'SimHei', size: 27, bold: true, color: '1F4E79' },
        paragraph: { spacing: { before: 100, after: 130 }, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: 'SimHei', size: 23, bold: true, color: '1F4E79' },
        paragraph: { spacing: { before: 90, after: 80 }, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: 'SimHei', size: 21, bold: true, color: '34495E' },
        paragraph: { spacing: { before: 70, after: 55 }, outlineLevel: 2 } },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1000, right: 1440, bottom: 1000, left: 1440 },
      },
    },
    headers: {
      default: new Header({ children: [new Paragraph({
        alignment: AlignmentType.RIGHT,
        spacing: { after: 30 },
        border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: '2471A3', space: 1 } },
        children: [run('智协同控｜项目研究方案·技术方向', { font: 'SimHei', size: 16, color: '5D6D7E' })],
      })] }),
    },
    footers: {
      default: new Footer({ children: [new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 30 },
        children: [run('局部避障与路径重规划  ·  ', { font: 'SimSun', size: 16, color: '7B7D7D' }), new TextRun({ children: [PageNumber.CURRENT], font: 'Times New Roman', size: 16, color: '7B7D7D' })],
      })] }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(output, buffer);
  console.log(`Wrote ${output}`);
});

