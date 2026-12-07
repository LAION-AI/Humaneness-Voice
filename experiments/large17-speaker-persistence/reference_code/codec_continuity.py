"""Warm the pinned streaming codec with a short, already emitted audio prefix."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_PREFIX = ContextVar("robby_codec_prefix", default=None)
PRIME_FRAMES = 12


@contextmanager
def codec_prefix(codes):
    token = _PREFIX.set(codes)
    try:
        yield
    finally:
        _PREFIX.reset(token)


def install_codec_primer():
    """Add a request-local priming hook after the upstream codec reset."""
    from performance_core import StreamingCodec

    enter = StreamingCodec.__enter__
    if getattr(enter, "_robby_primes_codec", False):
        return

    @wraps(enter)
    def enter_with_prefix(stream):
        result = enter(stream)
        prefix = _PREFIX.get()
        if prefix is not None and len(prefix):
            try:
                graphs = stream.graphs
                batch = getattr(graphs, "batch_size", 1) if graphs is not None else getattr(
                    stream, "_robby_batch_size", 1
                )
                device = next(stream.codec.parameters()).device
                codes = prefix[-PRIME_FRAMES:].to(device).unsqueeze(0).expand(batch, -1, -1)
                result.decode(codes.contiguous())
            except BaseException as error:
                stream.__exit__(type(error), error, error.__traceback__)
                raise
        return result

    # The upstream SearchStreamingCodec inherits this enter method. Its graph
    # already exposes batch_size. Record the constructor size for eager codecs.
    init = StreamingCodec.__init__

    @wraps(init)
    def init_with_size(stream, codec, batch_size, audio_pad=-1):
        init(stream, codec, batch_size, audio_pad)
        stream._robby_batch_size = batch_size

    enter_with_prefix._robby_primes_codec = True
    StreamingCodec.__init__ = init_with_size
    StreamingCodec.__enter__ = enter_with_prefix
