"""Select a generation backend without importing unused native dependencies."""

from importlib import import_module

DECODERS = {
    "none": ("MyAgent.utils.decode", "decode"),
    "mareuse-d": ("MyAgent.speculation.collab", "collab_decode"),
    "recycling": ("MyAgent.speculation.recycling", "recycling_decode"),
    "racer": ("MyAgent.speculation.racer", "racer_decode"),
    "samd": ("MyAgent.speculation.samd", "samd_decode"),
}


def load_decoder(method):
    module, function = DECODERS[method]
    return getattr(import_module(module), function)


def decoder_options(method, temperature, agent_role, agent_name):
    if method == "none":
        return {}
    options = {"temperature": temperature}
    if method == "mareuse-d":
        from .collab import normalize_global_role

        options["global_role"] = normalize_global_role(agent_role, agent_name)
    return options
