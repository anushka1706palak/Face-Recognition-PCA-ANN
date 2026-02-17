import numpy as np


class PCAEigenFaces:

    def __init__(self, k):
        self.k = k
        self.mean_face = None
        self.eigenfaces = None

    def fit(self, face_db):
        """
        face_db shape = (mn, p)
        """

        # STEP 2: Mean calculation
        self.mean_face = np.mean(face_db, axis=1, keepdims=True)

        # STEP 3: Mean zero
        delta = face_db - self.mean_face   # (mn, p)

        # STEP 4: Surrogate covariance (p x p)
        C = np.dot(delta.T, delta)

        # STEP 5: Eigen decomposition
        eig_vals, eig_vecs = np.linalg.eigh(C)

        # STEP 6: Sort descending
        idx = np.argsort(eig_vals)[::-1]
        eig_vals = eig_vals[idx]
        eig_vecs = eig_vecs[:, idx]

        # select top-k
        eig_vecs = eig_vecs[:, :self.k]

        # STEP 7: Generate eigenfaces
        eigenfaces = np.dot(delta, eig_vecs)

        # Normalize
        eigenfaces = eigenfaces / np.linalg.norm(
            eigenfaces, axis=0, keepdims=True
        )

        self.eigenfaces = eigenfaces.T   # (k, mn)

        # STEP 8: Generate signatures
        signatures = np.dot(self.eigenfaces, delta)  # (k, p)

        return signatures

    def project(self, face_vector):
        """
        Testing step projection
        """
        face_zero = face_vector.reshape(-1, 1) - self.mean_face
        omega = np.dot(self.eigenfaces, face_zero)
        return omega

    def distance_from_database(self, omega, signatures):
        dists = np.linalg.norm(signatures - omega, axis=0)
        return np.min(dists)

