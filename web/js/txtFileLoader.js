import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const EXTENSION_NAME = "ZF.Helper.TxtFileLoader";
const NODE_NAME = "ZFLoadTextFile";

function findWidget(node, name) {
	return node.widgets?.find((widget) => widget.name === name);
}

function markChanged(node) {
	node.graph?.setDirtyCanvas?.(true, true);
	node.setDirtyCanvas?.(true, true);
}

async function scanTxtFiles(node, preserveCurrent = false) {
	const directoryWidget = findWidget(node, "directory");
	const fileWidget = findWidget(node, "file_name");
	const refreshWidget = node.__zfTxtRefreshWidget;
	if (!directoryWidget || !fileWidget) return;

	if (refreshWidget) refreshWidget.value = "扫描中…";
	try {
		const response = await api.fetchApi(
			`/zf-helper/txt-files?directory=${encodeURIComponent(String(directoryWidget.value || "TXT"))}`,
			{ cache: "no-store" },
		);
		const data = await response.json();
		if (!response.ok) throw new Error(data?.error || `HTTP ${response.status}`);

		const files = Array.isArray(data?.files) ? data.files.map(String) : [];
		const current = String(fileWidget.value || "");
		fileWidget.options ??= {};
		fileWidget.options.values = files.length ? files : [""];

		let nextValue = current;
		if (!files.includes(current)) {
			nextValue = preserveCurrent && current ? current : (files[0] || "");
			if (preserveCurrent && current) {
				fileWidget.options.values = [current, ...files];
			}
		}
		if (nextValue !== current) {
			fileWidget.value = nextValue;
			fileWidget.callback?.(nextValue);
		}

		if (refreshWidget) {
			refreshWidget.value = files.length ? `刷新列表（${files.length} 个）` : "刷新列表（无 TXT）";
		}
		fileWidget.label = files.length ? "文件名称（不含 .txt）" : "文件名称（未扫描到 TXT）";
		markChanged(node);
	} catch (error) {
		console.warn(`[${EXTENSION_NAME}] TXT scan failed`, error);
		if (refreshWidget) refreshWidget.value = "扫描失败，点击重试";
		fileWidget.label = "文件名称（扫描失败）";
		markChanged(node);
	}
}

function attachTxtFileLoader(node) {
	if (node.__zfTxtFileLoaderAttached) {
		node.__zfScanTxtFiles?.(true);
		return;
	}

	const directoryWidget = findWidget(node, "directory");
	const fileWidget = findWidget(node, "file_name");
	if (!directoryWidget || !fileWidget) return;
	node.__zfTxtFileLoaderAttached = true;

	fileWidget.label = "文件名称（不含 .txt）";
	fileWidget.options ??= {};
	fileWidget.options.values = fileWidget.value ? [String(fileWidget.value)] : [""];

	const refreshWidget = node.addWidget(
		"button",
		"扫描 TXT 文件夹",
		"刷新列表",
		() => scanTxtFiles(node, false),
		{ serialize: false },
	);
	refreshWidget.serialize = false;
	node.__zfTxtRefreshWidget = refreshWidget;
	node.__zfScanTxtFiles = (preserveCurrent = false) => scanTxtFiles(node, preserveCurrent);

	let scanTimer = null;
	const originalDirectoryCallback = directoryWidget.callback;
	directoryWidget.callback = function (value) {
		originalDirectoryCallback?.call(this, value);
		clearTimeout(scanTimer);
		scanTimer = setTimeout(() => scanTxtFiles(node, false), 450);
	};

	const computed = node.computeSize?.();
	if (computed) {
		node.setSize([
			Math.max(330, node.size?.[0] || 0),
			Math.max(computed[1], node.size?.[1] || 0),
		]);
	}
	setTimeout(() => scanTxtFiles(node, true), 100);
}

app.registerExtension({
	name: EXTENSION_NAME,
	async beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name !== NODE_NAME) return;
		const originalCreated = nodeType.prototype.onNodeCreated;
		const originalConfigure = nodeType.prototype.onConfigure;
		nodeType.prototype.onNodeCreated = function () {
			originalCreated?.apply(this, arguments);
			setTimeout(() => attachTxtFileLoader(this), 0);
		};
		nodeType.prototype.onConfigure = function () {
			originalConfigure?.apply(this, arguments);
			setTimeout(() => attachTxtFileLoader(this), 0);
		};
	},
});
