from aiohttp import web

from server import PromptServer

from .nodes import _scan_txt_file_names


prompt_server = getattr(PromptServer, "instance", None)

if prompt_server is not None:
    @prompt_server.routes.get("/zf-helper/txt-files")
    async def zf_helper_txt_files(request):
        directory = request.query.get("directory", "TXT")
        try:
            resolved_directory, files = _scan_txt_file_names(directory)
            return web.json_response({
                "directory": resolved_directory,
                "files": files,
            })
        except (OSError, ValueError) as error:
            return web.json_response({"error": str(error), "files": []}, status=400)
