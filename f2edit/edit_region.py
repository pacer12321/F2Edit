"""Which target rows of a chunk stay active after the first denoising step."""
import torch
import torch.nn.functional as F

HEAD_THRESHOLD = 0.5     # edit-region head
CHANGE_MAD = 8.0         # latent change: median + 8 MAD ...
CHANGE_MIN = 0.15        # ... but at least this
FULL_CHUNK = 0.5         # from this active share on, the chunk and all later ones compute every row
MAD_TO_STD = 1.4826


def _changed(x0, source):
    """Rows whose predicted clean latent differs from the source, after removing the global tone drift."""
    d = x0.float() - source.float()
    d = d - d.median(dim=0).values
    score = d.abs().mean(-1)
    med = score.median()
    mad = (score - med).abs().median() * MAD_TO_STD
    return (score > max(float(med + CHANGE_MAD * mad), CHANGE_MIN)).float()


def select_rows(head, x0, source, frames, grid, previous=None):
    """head [N, 4] probabilities, x0 and source [N, C] rows of one chunk.

    Returns the active rows [N] (bool), the undilated mask [frames, h, w] for the next chunk, and whether the edit covers so
    much of the chunk that all rows should be computed. The temporal dilation looks back into the previous chunk, never ahead.
    """
    h, w = grid
    raw = torch.maximum((head.float().max(-1).values > HEAD_THRESHOLD).float().view(frames, h, w),
                        _changed(x0, source).view(frames, h, w).to(head.device))
    if float(raw.mean()) >= FULL_CHUNK:
        return torch.ones(frames * h * w, dtype=torch.bool, device=x0.device), raw, True
    before = previous.to(raw.device)[-1:] if previous is not None else raw.new_zeros((1, h, w))
    ext = torch.cat([before, raw, raw.new_zeros((1, h, w))])[None, None]
    a = F.max_pool3d(ext, 3, stride=1, padding=(0, 1, 1))[0, 0] > 0.5
    # fill temporal gaps, and keep a position for the whole chunk once it is active in a quarter of the frames
    t = torch.arange(frames, device=a.device)[:, None, None]
    first, last = a.float().argmax(0), frames - 1 - a.flip(0).float().argmax(0)
    a = ((t >= first) & (t <= last) & a.any(0)) | (a.float().mean(0) >= 0.25).expand_as(a)
    return a.reshape(-1).to(x0.device), raw, False


def changed_region(x0, source, frames, grid, dilate=2):
    """Region that changed in a finished chunk [h, w]; it is added to the active rows of the next chunk."""
    m = _changed(x0, source).view(frames, *grid).amax(0)
    return F.max_pool2d(m[None, None], 2 * dilate + 1, stride=1, padding=dilate)[0, 0] > 0.5
