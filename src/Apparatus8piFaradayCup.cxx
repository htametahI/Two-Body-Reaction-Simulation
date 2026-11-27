
#include "Apparatus8piFaradayCup.hh"

#include "G4Box.hh"
#include "G4Tubs.hh"
#include "G4Colour.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4Polycone.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh" // new version geant4.10 requires units
#include "G4VisAttributes.hh"

Apparatus8piFaradayCup::Apparatus8piFaradayCup()
{
	/////////////////////////////////////////////////////////////////////
	// Apparatus8piFaradayCup Physical Properties
	/////////////////////////////////////////////////////////////////////

	fFaradayCupHolderMat  = "Peek";

}// end ::Apparatus8piFaradayCup

Apparatus8piFaradayCup::~Apparatus8piFaradayCup()
{}// end ::~Apparatus8piFaradayCup

///////////////////////////////////////////////////////////////////////
// Build() builds the Faraday cup in its own frame, then places it with 'placement'
///////////////////////////////////////////////////////////////////////
void Apparatus8piFaradayCup::Build(G4LogicalVolume* expHallLog, const G4Transform3D& placement)
{ 
    fExpHallLog = expHallLog;
    fPlacement = placement;

    BuildApparatus8piFaradayCup();             

    PlaceApparatus8piFaradayCup();

}//end ::Build

void Apparatus8piFaradayCup::BuildApparatus8piFaradayCup()
{
    // ============== Dimensions ====================

    // Holder, Ref drawing IEM0223B-Rev.A
    const G4double holderWidth  = 25.4 * mm;
    const G4double holderLength = 25.4 * mm;
    const G4double holderDepth  = 21.4 * mm;

    // Distance from the front face of the holder (-z) to the front face of the cup body
    const G4double bodyFrontOffset = 5.5 * mm;

    // Body, ref drawing IEM0225B-Rev.A: long tube -> cone -> short tune, all on the z axis
    const G4double r1i = 7.14 / 2. * mm,  r1o = 8.33 / 2. * mm, L1 = 11.5 * mm; // The longer part
    const G4double r2i = 2.184 / 2. * mm, r2o = 3.2 / 2. * mm,  L2 = 3.2 * mm; // The shorter part (bolt goes here for current reading. 2-56 tap)
    const G4double Lc = 16.7 * mm - L1 - L2; // conical part in between (2 mm)
    const G4double bodyLength = L1 + Lc + L2;

    // Collimator, ref drawing IEM0227B-Rev.A
    const G4double collDiscRadius = 25.4 / 2. * mm;
    const G4double collHoleRadius = 2.0 / 2. * mm;
    const G4double collThick = 0.254 * mm;

    // =============== Body (tantalum) =================
    // Body frame: z = 0 is the front face, the body extends towards +z.
    const G4double zBody[4] = {0., L1, L1 + Lc, bodyLength};
    const G4double rInnerBody[4] = {r1i, r1i, r2i, r2i};
    const G4double rOuterBody[4] = {r1o, r1o, r2o, r2o}; 
    G4Polycone* faradayCupBody = new G4Polycone("FaradayCupBody", 0., 360. * deg, 4, zBody, rInnerBody, rOuterBody);
    
    G4NistManager *nist = G4NistManager::Instance();
    G4Material* bodyMat = nist->FindOrBuildMaterial("G4_Ta");    

    G4VisAttributes* visAtt = new G4VisAttributes(G4Colour(0.0, 1.0, 0.0));
    visAtt->SetVisibility(true);

    fFaradayCupBodyLog = new G4LogicalVolume(faradayCupBody, bodyMat, "FaradayCupBodyLog", 0, 0, 0);
    fFaradayCupBodyLog->SetVisAttributes(visAtt);

    // =============== Holder (PEEK) minus the cavity for the body =============
    G4Box* holderBox = new G4Box("FaradayCupHolderBox", holderWidth / 2., holderLength / 2., holderDepth / 2.);

    // Cavity = SOLID version of the body's outer profile (inner radius 0) plus a bore out the front face
    const G4double zCavStart = -(bodyFrontOffset + 1. * mm);
    const G4double zCavity[4] = {zCavStart, L1, L1 + Lc, bodyLength};
    const G4double rInnerCavity[4] = {0., 0., 0., 0.};
    const G4double rOuterCavity[4] = {r1o, r1o, r2o, r2o};
    G4Polycone* cavity = new G4Polycone("FaradayCupCavity", 0., 360. * deg, 4, zCavity, rInnerCavity, rOuterCavity);

    // Body frame origin in the cup frame (holder center  = cup frame origin)
    fBodyPosInHolder = G4ThreeVector(0., 0., -holderDepth/2. + bodyFrontOffset);

    G4SubtractionSolid* faradayCupHolder = new G4SubtractionSolid("FaradayCupHolder", holderBox, cavity, nullptr, fBodyPosInHolder);

    G4Material* holderMat = G4Material::GetMaterial(fFaradayCupHolderMat);   

    visAtt = new G4VisAttributes(G4Colour(0.4, 0.2, 1.0));
    visAtt->SetVisibility(true);
    fFaradayCupHolderLog = new G4LogicalVolume(faradayCupHolder, holderMat, "FaradayCupHolderLog", 0, 0, 0);
    fFaradayCupHolderLog->SetVisAttributes(visAtt);

    // =============== Collimator ===================
    G4Tubs* collTub = new G4Tubs("FaradayCupColl", collHoleRadius, collDiscRadius, collThick / 2., 0., 360. * deg);

    // On front face of the holder
    fCollPosInHolder = G4ThreeVector(0., 0., -holderDepth/2. - collThick);

    G4Material* collMat = nist->FindOrBuildMaterial("G4_Ta"); 
    
    visAtt = new G4VisAttributes(G4Colour(1.0, 0.0, 0.0));
    visAtt->SetVisibility(true);

    fFaradayCupCollLog = new G4LogicalVolume(collTub, collMat, "FaradayCupCollLog", 0, 0, 0);
    fFaradayCupCollLog->SetVisAttributes(visAtt);

    G4cout << "Faraday cup: body front face " << bodyFrontOffset / mm << " mm behind the holder front face, "
           << "body rear end " << (fBodyPosInHolder.z() + bodyLength - holderDepth / 2.) / mm
           << " mm beyond the holder rear face. Collimator " << (fCollPosInHolder.z() + holderDepth / 2. + collThick) / mm
           << " mm from holder front face." << G4endl;

}//end ::BuildApparatus8piFaradayCup

///////////////////////////////////////////////////////////////////////
//methods used in Build()
///////////////////////////////////////////////////////////////////////

void Apparatus8piFaradayCup::PlaceApparatus8piFaradayCup()
{
    // Holder and body are siblings in the hall. Both get the same rigid transform: the body is
    // first shifted to its place insider the holder.
    // Establish physical volumes

    fFaradayCupHolderPhys = new G4PVPlacement(fPlacement, fFaradayCupHolderLog, "FaradayCupHolderPhys", fExpHallLog, false, 0, true);
    
    fFaradayCupBodyPhys = new G4PVPlacement(fPlacement * G4Translate3D(fBodyPosInHolder), fFaradayCupBodyLog, "FaradayCupBodyPhys", fExpHallLog, false, 0, true);

    fFaradayCupCollPhys = new G4PVPlacement(fPlacement * G4Translate3D(fCollPosInHolder), fFaradayCupCollLog, "FaradayCupCollPhys", fExpHallLog, false, 0, true);

}//end ::PlaceApparatus8piFaradayCupHolder()
